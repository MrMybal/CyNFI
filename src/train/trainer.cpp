// Copyright (c) 2026 CyNFI Contributors
// SPDX-License-Identifier: MIT

#include "cynfi/train/trainer.hpp"

#include "cynfi/core/optical_flow.hpp"
#include "cynfi/core/scene_cut.hpp"
#include "cynfi/core/warp.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>

#ifdef CYNFI_HAS_VULKAN
#include "cynfi/train/trainer_gpu.hpp"
#endif

namespace cynfi {

namespace {

void initializeNeutralBlendWeights(cynnl::CpuNetwork& net) {
    // Initialize output layer bias slightly towards center tap (j=4) so initial reconstruction starts clean!
    const auto& layers = net.mlp().layers();
    if (layers.empty()) return;
    const auto& outLay = layers.back();
    if (outLay.outDim < kNfiOutputDim) return;

    auto& master = net.mlpMasterParams();
    auto& ema    = net.mlpEmaParams();
    // Output bias: z[0] = 0 (m = 0.5), z[1+4] = +1.5 (favor center tap over blur initially)
    master[outLay.biasOffset + 0u] = 0.0f;
    ema[outLay.biasOffset + 0u]    = 0.0f;
    for (uint32_t j = 0; j < 9u; ++j) {
        const float b = (j == 4u) ? 1.5f : 0.0f;
        master[outLay.biasOffset + 1u + j] = b;
        ema[outLay.biasOffset + 1u + j]    = b;
    }
    net.syncDerivedWeights();
}

struct DatasetEval {
    QualityMetrics analytical{}, neural{};
    QualityMetrics disoccAnalytical{}, disoccNeural{};
    QualityMetrics shadowAnalytical{}, shadowNeural{};
};

DatasetEval evaluateDatasetCpu(const std::vector<NfiTrainSample>& dataset,
                               const WarpConfig& warpCfg,
                               const cynnl::CpuNetwork& net) {
    DatasetEval rep{};
    double aPsnr = 0.0, aSsim = 0.0, nPsnr = 0.0, nSsim = 0.0;
    double daPsnr = 0.0, dnPsnr = 0.0, saPsnr = 0.0, snPsnr = 0.0;
    uint32_t cnt = 0, dCnt = 0, sCnt = 0;

    std::vector<Float4> aOut, nOut;
    for (const auto& s : dataset) {
        const uint32_t W = s.warp.width;
        const uint32_t H = s.warp.height;
        const size_t N = static_cast<size_t>(W) * H;
        aOut.resize(N);
        nOut.resize(N);

        runAnalyticalBlendCpu(s.warp, s.fraction, s.mode, warpCfg, aOut);
        runNeuralBlendCpu(s.warp, s.fraction, s.mode, warpCfg, net, true, cynnl::CpuPrecisionMode::Fp32, nOut);

        const auto am = computeImageMetrics(aOut, s.gtColor, W, H);
        const auto nm = computeImageMetrics(nOut, s.gtColor, W, H);
        aPsnr += am.psnr; aSsim += am.ssim;
        nPsnr += nm.psnr; nSsim += nm.ssim;
        ++cnt;

        if (!s.disoccMask.empty()) {
            const auto dam = computeImageMetrics(aOut, s.gtColor, W, H, s.disoccMask);
            const auto dnm = computeImageMetrics(nOut, s.gtColor, W, H, s.disoccMask);
            if (dam.pixelCount > 0) {
                daPsnr += dam.psnr;
                dnPsnr += dnm.psnr;
                ++dCnt;
            }
        }
        if (!s.shadowReflMask.empty()) {
            const auto sam = computeImageMetrics(aOut, s.gtColor, W, H, s.shadowReflMask);
            const auto snm = computeImageMetrics(nOut, s.gtColor, W, H, s.shadowReflMask);
            if (sam.pixelCount > 0) {
                saPsnr += sam.psnr;
                snPsnr += snm.psnr;
                ++sCnt;
            }
        }
    }

    if (cnt > 0) {
        rep.analytical.psnr = aPsnr / cnt;
        rep.analytical.ssim = aSsim / cnt;
        rep.neural.psnr     = nPsnr / cnt;
        rep.neural.ssim     = nSsim / cnt;
    }
    if (dCnt > 0) {
        rep.disoccAnalytical.psnr = daPsnr / dCnt;
        rep.disoccNeural.psnr     = dnPsnr / dCnt;
    }
    if (sCnt > 0) {
        rep.shadowAnalytical.psnr = saPsnr / sCnt;
        rep.shadowNeural.psnr     = snPsnr / sCnt;
    }
    return rep;
}

// Training set metrics always go to train*Eval; the headline metrics come from the held-out
// validation set when there is one, otherwise from the training set (flagged by validationSamples == 0).
void fillReportMetrics(const std::vector<NfiTrainSample>& train,
                       const std::vector<NfiTrainSample>& validation,
                       const WarpConfig& warpCfg,
                       const cynnl::CpuNetwork& net,
                       NfiTrainReport& rep) {
    const DatasetEval tr = evaluateDatasetCpu(train, warpCfg, net);
    rep.trainAnalyticalEval = tr.analytical;
    rep.trainNeuralEval     = tr.neural;
    const DatasetEval ev = validation.empty() ? tr : evaluateDatasetCpu(validation, warpCfg, net);
    rep.validationSamples = static_cast<uint32_t>(validation.size());
    rep.analyticalEval   = ev.analytical;
    rep.neuralEval       = ev.neural;
    rep.disoccAnalytical = ev.disoccAnalytical;
    rep.disoccNeural     = ev.disoccNeural;
    rep.shadowAnalytical = ev.shadowAnalytical;
    rep.shadowNeural     = ev.shadowNeural;
}

} // namespace

namespace {

// Window k of the synthetic animation starts at kSeqStart + k * kSeqStride. A window reads frames
// up to t0 + 1.75 * frameDt (extrapolation GT at fraction 0.75), so the held-out windows start
// kValidationGap after the last training window and are offset by a non-multiple of the stride.
constexpr float kSeqStart     = 0.25f;
constexpr float kSeqStride    = 0.55f;
constexpr float kValidationGap = 2.0f + 0.13f;

// Status of the frame sizes a training configuration asks for.
Status validateTrainFrameSizes(const NfiTrainConfig& cfg) {
    constexpr uint32_t kMaxSide = 16384u;
    if (cfg.trainWidth == 0u || cfg.trainHeight == 0u || cfg.trainWidth > kMaxSide || cfg.trainHeight > kMaxSide) {
        return Status::error(StatusCode::InvalidArgument, "trainWidth / trainHeight must be in [1, 16384]");
    }
    if (cfg.resolutionScales.empty()) {
        return Status::error(StatusCode::InvalidArgument, "resolutionScales must hold at least one scale");
    }
    for (float s : cfg.resolutionScales) {
        if (!std::isfinite(s) || !(s > 0.0f) ||
            static_cast<double>(std::max(cfg.trainWidth, cfg.trainHeight)) * static_cast<double>(s) >
                static_cast<double>(kMaxSide)) {
            return Status::error(StatusCode::InvalidArgument,
                                 "resolutionScales must be finite, > 0 and keep both sides within 16384 pixels");
        }
    }
    return Status::success();
}

// everyScale: each window at every resolution scale, otherwise window k at scale k % n only.
std::vector<NfiTrainSample> buildSyntheticDatasetWindows(const NfiTrainConfig& cfg,
                                                         float firstT0, uint32_t windowCount,
                                                         bool everyScale) {
    std::vector<NfiTrainSample> dataset;
    if (!validateTrainFrameSizes(cfg).ok()) return dataset;
    const std::array<float, 5> fracs = {0.25f, 1.0f / 3.0f, 0.5f, 2.0f / 3.0f, 0.75f};

    SyntheticSceneConfig sc{};
    sc.frameDt = 1.0f;
    sc.includeHud = false;

    const uint32_t scaleCount = static_cast<uint32_t>(cfg.resolutionScales.size());
    const uint32_t seqCount = everyScale ? windowCount * scaleCount : windowCount;
    dataset.reserve(static_cast<size_t>(seqCount) * fracs.size());

    LumaPyramid pyr0{}, pyr1{};
    HybridFlowResult flow{};

    for (uint32_t seq = 0; seq < seqCount; ++seq) {
        const uint32_t window = everyScale ? seq / scaleCount : seq;
        const NfiTrainFrameSize size = scaledTrainFrameSize(cfg, cfg.resolutionScales[seq % scaleCount]);
        sc.width = size.width;
        sc.height = size.height;
        const float t0 = firstT0 + static_cast<float>(window) * kSeqStride;
        const float t1 = t0 + sc.frameDt;

        const SyntheticFrameData f0 = renderSyntheticScene3D(t0, sc);
        const SyntheticFrameData f1 = renderSyntheticScene3D(t1, sc);

        CpuFrameInputs in{};
        in.width  = sc.width;
        in.height = sc.height;
        in.color0 = f0.color;
        in.color1 = f1.color;
        in.depth0 = f0.depth;
        in.depth1 = f1.depth;
        in.mv0To1 = f0.mvToNext;
        in.mv1To0 = f1.mvToPrev;

        buildLumaPyramidCpu(in.color0, in.width, in.height, pyr0);
        buildLumaPyramidCpu(in.color1, in.width, in.height, pyr1);
        computeHybridOpticalFlowCpu(in, pyr0, pyr1, cfg.pipeline.opticalFlow, flow);

        // Select fractions (all 5 for first sequences, stride for speed if many)
        for (size_t fi = 0; fi < fracs.size(); ++fi) {
            const float f = fracs[fi];
            const float targetTime = (cfg.mode == GenerationMode::Interpolation) ? (t0 + f * sc.frameDt)
                                                                                 : (t1 + f * sc.frameDt);
            const SyntheticFrameData gt = renderSyntheticScene3D(targetTime, sc);

            NfiTrainSample sample{};
            sample.fraction = f;
            sample.mode = cfg.mode;
            if (cfg.mode == GenerationMode::Interpolation) {
                bidirWarpZCpu(in, flow, f, cfg.pipeline.warp, sample.warp);
            } else {
                extrapWarpZCpu(in, flow, f, cfg.pipeline.warp, sample.warp);
            }
            sample.gtColor = gt.color;
            sample.disoccMask = computeDisocclusionMask(f0, f1, gt);
            sample.shadowReflMask = gt.shadowReflMask;
            dataset.push_back(std::move(sample));
        }
    }
    return dataset;
}

} // namespace

NfiTrainFrameSize scaledTrainFrameSize(const NfiTrainConfig& cfg, float scale) noexcept {
    const auto side = [scale](uint32_t v) {
        return std::max(1u, static_cast<uint32_t>(std::lround(static_cast<double>(v) * static_cast<double>(scale))));
    };
    return {side(cfg.trainWidth), side(cfg.trainHeight)};
}

std::vector<NfiTrainSample> buildSyntheticTrainDataset(const NfiTrainConfig& cfg) {
    return buildSyntheticDatasetWindows(cfg, kSeqStart, std::max(1u, cfg.numSequences), false);
}

std::vector<NfiTrainSample> buildSyntheticValidationDataset(const NfiTrainConfig& cfg) {
    if (cfg.numValidationSequences == 0u) return {};
    const uint32_t trainCount = std::max(1u, cfg.numSequences);
    const float firstT0 = kSeqStart + static_cast<float>(trainCount - 1u) * kSeqStride + kValidationGap;
    return buildSyntheticDatasetWindows(cfg, firstT0, cfg.numValidationSequences, true);
}

Result<std::pair<cynnl::CpuNetwork, NfiTrainReport>> trainNfiModel(const NfiTrainConfig& cfg) {
    const auto tStart = std::chrono::steady_clock::now();

    if (auto st = validateTrainFrameSizes(cfg); !st.ok()) return st;
    auto dataset = buildSyntheticTrainDataset(cfg);
    if (dataset.empty()) {
        return Status::error(StatusCode::InvalidArgument, "Empty training dataset");
    }
    const auto validation = buildSyntheticValidationDataset(cfg);

    auto netCfg = makeNfiNetworkConfig(cfg.preset, cfg.seed, cfg.learningRate);
    auto netRes = cynnl::CpuNetwork::create(netCfg);
    if (!netRes.ok()) {
        return netRes.status();
    }
    cynnl::CpuNetwork net = std::move(netRes.value());
    initializeNeutralBlendWeights(net);

#ifdef CYNFI_HAS_VULKAN
    if (cfg.backend == TrainBackend::Gpu || cfg.backend == TrainBackend::Auto) {
        auto gpuRes = vk::trainNfiModelGpu(cfg, dataset, net);
        if (gpuRes.ok()) {
            const auto tEnd = std::chrono::steady_clock::now();
            gpuRes.value().elapsedSec = std::chrono::duration<double>(tEnd - tStart).count();
            fillReportMetrics(dataset, validation, cfg.pipeline.warp, net, gpuRes.value());
            return std::make_pair(std::move(net), std::move(gpuRes.value()));
        }
        if (cfg.backend == TrainBackend::Gpu) {
            return gpuRes.status();
        }
        if (cfg.verbose) {
            std::cout << "[cynfi-train] GPU backend unavailable (" << gpuRes.status().message
                      << "), falling back to CPU.\n";
        }
    }
#else
    if (cfg.backend == TrainBackend::Gpu) {
        return Status::error(StatusCode::Unsupported,
                             "Built without Vulkan support (-DCYNFI_ENABLE_VULKAN=OFF)");
    }
#endif

    // Pure C++20 CPU end-to-end training via CyNNL CpuNetwork::trainStepFromOutputGrad (0.3)
    NfiTrainReport rep{};
    rep.usedBackend = TrainBackend::Cpu;
    rep.deviceName  = "CPU (C++20)";

    // Samples can have different sizes (resolutionScales): the scratch buffers fit the largest one.
    const auto pixelCount = [](const NfiTrainSample& s) { return static_cast<size_t>(s.warp.width) * s.warp.height; };
    size_t maxPixels = 0;
    size_t totalPixels = 0;
    for (const auto& s : dataset) {
        maxPixels = std::max(maxPixels, pixelCount(s));
        totalPixels += pixelCount(s);
    }

    // Features and blend contexts depend only on the warp, never on the MLP weights: extract both
    // once per sample. Contexts are cached while they fit in kContextCacheBudget, otherwise they
    // are rebuilt at every step (same result, more time).
    constexpr size_t kContextCacheBudget = size_t{1} << 30; // 1 GiB
    const bool cacheContexts =
        totalPixels * sizeof(PixelBlendContext) <= kContextCacheBudget;
    std::vector<std::vector<float>> allFeatures(dataset.size());
    std::vector<std::vector<PixelBlendContext>> allContexts(cacheContexts ? dataset.size() : 0u);
    std::vector<PixelBlendContext> stepContexts(cacheContexts ? 0u : maxPixels);
    for (size_t si = 0; si < dataset.size(); ++si) {
        const size_t N = pixelCount(dataset[si]);
        allFeatures[si].resize(N * kNfiFeatureDim);
        std::span<PixelBlendContext> ctxOut = cacheContexts
            ? std::span<PixelBlendContext>((allContexts[si] = std::vector<PixelBlendContext>(N)))
            : std::span<PixelBlendContext>(stepContexts).first(N);
        extractFrameBlendContexts(dataset[si].warp, dataset[si].fraction, dataset[si].mode,
                                  cfg.pipeline.warp, cfg.loss, ctxOut, allFeatures[si]);
    }

    std::vector<float> logitsBuf(maxPixels * kNfiOutputDim);
    std::vector<float> outGradBuf(maxPixels * kNfiOutputDim);
    std::vector<size_t> order(dataset.size());
    std::iota(order.begin(), order.end(), 0u);
    cynnl::Rng rng(cfg.seed);

    for (uint32_t ep = 0; ep < cfg.epochs; ++ep) {
        // Deterministic Fisher-Yates shuffle
        for (size_t i = order.size(); i > 1; --i) {
            const size_t j = rng.nextU32() % static_cast<uint32_t>(i);
            std::swap(order[i - 1], order[j]);
        }

        double epLoss = 0.0;
        for (size_t si : order) {
            const auto& s = dataset[si];
            const uint32_t N = static_cast<uint32_t>(pixelCount(s));
            const std::span<float> logits  = std::span<float>(logitsBuf).first(static_cast<size_t>(N) * kNfiOutputDim);
            const std::span<float> outGrad = std::span<float>(outGradBuf).first(static_cast<size_t>(N) * kNfiOutputDim);
            const float gradScale = 1.0f / static_cast<float>(N); // mean loss: dL/dz = g / N
            // Forward with the master weights (useEmaWeights = false): the gradient must be taken
            // at the parameters trainStepFromOutputGrad updates.
            net.infer(allFeatures[si], logits, N, false, cynnl::CpuPrecisionMode::Fp32, 0u);
            std::span<const PixelBlendContext> ctx;
            if (cacheContexts) {
                ctx = allContexts[si];
            } else {
                const auto stepCtx = std::span<PixelBlendContext>(stepContexts).first(N);
                extractFrameBlendContexts(s.warp, s.fraction, s.mode, cfg.pipeline.warp, cfg.loss, stepCtx);
                ctx = stepCtx;
            }
            const auto lr = computeNfiOutputGradFromContextsCpu(ctx, s.warp.width, s.warp.height, logits, s.gtColor, cfg.loss, outGrad);
            epLoss += lr.totalLoss;
            auto stepRes = net.trainStepFromOutputGrad(allFeatures[si], outGrad, N, 0u, gradScale,
                                                       static_cast<float>(lr.totalLoss));
            if (!stepRes.ok()) return stepRes.status();
        }
        epLoss /= static_cast<double>(order.size());

        if (ep == 0u) rep.initialLoss = epLoss;
        rep.finalLoss = epLoss;

        if (cfg.verbose && (ep == 0u || ep + 1u == cfg.epochs || (ep + 1u) % 4u == 0u)) {
            std::cout << "[cynfi-train][CPU] epoch " << (ep + 1u) << "/" << cfg.epochs
                      << "  loss=" << epLoss << "\n";
        }
    }

    net.syncDerivedWeights();
    fillReportMetrics(dataset, validation, cfg.pipeline.warp, net, rep);

    const auto tEnd = std::chrono::steady_clock::now();
    rep.elapsedSec = std::chrono::duration<double>(tEnd - tStart).count();
    return std::make_pair(std::move(net), std::move(rep));
}

} // namespace cynfi
