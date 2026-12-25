#include "basalt/models/qwen4exp/shared_names.hpp"
#include "control_vectors.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace basalt::models::qwen4exp::cli {

// --control-vector-scaled: llama.cpp's `common_control_vector_load` (every file's `direction.<l>` times its scale,
// summed; layer 0 has none) and `llama_adapter_cvec::apply` with the projection-mode patch (project: the unit
// direction and its norm as the scale), into the tables `cvec_upload` takes.  `summary` is what INFO reports.
bool load_control_vectors(const Options& o, const basalt::core::ModelGeometry& g, std::string& summary, std::string& err) {
    const int64_t L = g.n_layers;
    int64_t N = g.n_embd;
    bool glp = false;
    float alpha = 1.0f;
    std::vector<float> data((size_t) (L * N));
    std::vector<bool> have((size_t) L, false);
    for (const auto& [path, scale] : o.cvec_files) {
        try {
            basalt::GgufFile f(path);
            const basalt::MetaValue* arch = f.get("general.architecture");
            if (arch == nullptr || arch->s != "controlvector") {
                err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
                return false;
            }
            const basalt::MetaValue* hint = f.get("controlvector.model_hint");
            if (const auto* version = f.get("glp.spec_version")) {
                const auto* mode = f.get("glp.mode");
                const auto* hook = f.get("glp.hook_point");
                const auto* rank = f.get("glp.rank");
                if (version->num() != 1 || !mode || mode->s != "project" || !rank || rank->num() != 1 ||
                    !hook || hook->s != "residual_stream_post_layer" || !hint || hint->s != "qwen4-35b-a3b" ||
                    L != 40 || g.n_embd != 2048 || g.hc != 4) {
                    err = path + ": expected Qwen4-35B-A3B rank-1 post-layer GLP v1";
                    return false;
                }
                if (o.cvec_files.size() != 1 || o.cvec_single >= 0 || !std::isfinite(scale)) {
                    err = path + ": GLP requires one per-layer file with a finite scale";
                    return false;
                }
                glp = true;
                alpha = scale;
                N = g.hc * g.n_embd;
                data.resize((size_t) (L * N));
            } else if (hint && hint->s != "qwen4exp") {
                basalt::log::warn("basalt generate", "%s was made for '%s', not qwen4exp", path.c_str(), hint->s.c_str());
            }
            int found = 0;
            for (const basalt::TensorInfo& t : f.tensors()) {
                if (t.name.rfind("direction.", 0) != 0) continue;
                const long l = std::strtol(t.name.c_str() + 10, nullptr, 10);
                if (glp && (l < 1 || l >= L || t.shape.size() != 1)) {
                    err = path + ": unexpected GLP tensor " + t.name;
                    return false;
                }
                if (l < 1 || l >= L) continue;   // layer 0 has no vector; past the model is ignored, as in llama.cpp
                if (t.type != 0 || t.elements() != (uint64_t) N) {
                    err = path + ": " + t.name + " must be " + std::to_string((long long) N) + " f32";
                    return false;
                }
                const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
                float* dst = data.data() + l * N;
                if (glp) {
                    double norm2 = 0;
                    for (int64_t j = 0; j < N; ++j) norm2 += (double) src[j] * src[j];
                    if (have[l] || t.name != "direction." + std::to_string(l) || !std::isfinite(norm2) ||
                        std::abs(norm2 - 1.0) > 1e-4) {
                        err = path + ": invalid GLP direction " + t.name;
                        return false;
                    }
                    std::copy_n(src, N, dst);
                } else {
                    for (int64_t j = 0; j < N; ++j) dst[j] += scale * src[j];
                }
                have[(size_t) l] = true;
                ++found;
            }
            if (glp && found != L - 1) { err = path + ": expected GLP layers 1..39"; return false; }
            if (found == 0) { err = path + ": no direction.<layer> tensors"; return false; }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    const int mode = glp ? 0 : o.cvec_mode;
    const int first = o.cvec_first <= 0 ? 1 : o.cvec_first;
    const int last = (o.cvec_last <= 0 || o.cvec_last >= L) ? (int) L - 1 : o.cvec_last;
    const int single = mode == 0 ? o.cvec_single : -1;
    if (single >= 0 && (single >= L || !have[(size_t) single])) {
        err = "--cvec-dir single:" + std::to_string(single) + ": the vector has no direction for that layer";
        return false;
    }
    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    int steered = 0;
    for (int64_t l = first; l <= last; ++l) {
        const int64_t src = single >= 0 ? single : l;
        if (!have[(size_t) src]) continue;
        const float* d = data.data() + (size_t) (src * N);
        if (glp) {
            s[l] = alpha;
            std::copy_n(d, N, dir.data() + l * N);
        } else if (mode == 0) {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) nrm += (double) d[j] * d[j];
            nrm = std::sqrt(nrm);
            if (nrm <= 0.0) continue;
            s[(size_t) l] = (float) nrm;
            for (int64_t j = 0; j < N; ++j) dir[(size_t) (l * N + j)] = (float) (d[j] / nrm);
        } else {
            s[(size_t) l] = 1.0f;
            std::copy(d, d + N, dir.begin() + (size_t) (l * N));
        }
        ++steered;
    }
    if (steered == 0) { err = "the control vector has no direction in layers " + std::to_string(first) + ".." + std::to_string(last); return false; }
    if (!basalt::kernels::cvec_upload(dir, s, mode, first, last, g.n_embd, g.hc, err)) return false;
    summary = std::string(mode == 0 ? "project" : "add") + ":" + std::to_string(first) + "-" + std::to_string(last) +
              (single >= 0 ? ":single" + std::to_string(single) : "");
    // the line llama.cpp's patched build prints, so a log shows the same thing
    basalt::log::info("basalt generate", "control vector mode = %s, dir = %s, layers %d..%d (%d steered)",
                 mode == 0 ? "project" : "add", single >= 0 ? "single" : "per-layer", first, last, steered);
    return true;
}

}  // namespace basalt::models::qwen4exp::cli
