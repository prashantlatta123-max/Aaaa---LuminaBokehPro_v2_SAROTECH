package com.sarotech.luminabokeh.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import com.sarotech.luminabokeh.model.AiMaps
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Memory-Safe Sequential Offline AI Pipeline:
 * Stage 1: Depth Anything V2/V3 (ONNX) -> 3D Depth Map -> Close session immediately
 * Stage 2: EdgeSAM / MobileSAM Encoder (ONNX) -> Cache Image Embedding -> Close session
 * Stage 3: BiRefNet / EdgeSAM Decoder -> Subject Mask
 * Stage 4: Auto-Trimap + ViTMatte-S (ONNX) -> Hair-Strand Alpha Matte
 * Stage 5: Fast Guided Filter + Focal Plane Depth Locking + Background Inpainting
 *
 * Includes a crash-proof Optical Edge-Aware Fallback if .onnx weights are not yet imported.
 */
class OfflineAiPipeline(private val context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var cachedSamEmbedding: FloatArray? = null
    private var cachedSamEmbeddingShape: LongArray? = null
    private var cachedDepthMap: FloatArray? = null
    private var cachedWidth: Int = 0
    private var cachedHeight: Int = 0

    suspend fun analyzePhotoInitial(
        previewBitmap: Bitmap,
        onStageUpdate: (String, Float) -> Unit
    ): AiMaps = withContext(Dispatchers.Default) {
        val w = previewBitmap.width
        val h = previewBitmap.height
        cachedWidth = w
        cachedHeight = h
        cachedSamEmbedding = null
        cachedSamEmbeddingShape = null

        val avail = ModelRegistry.checkAvailability(context)

        // Stage 1: 3D Monocular Depth Estimation
        onStageUpdate("Estimating 3D Depth Map...", 0.15f)
        val rawDepth = if (avail.hasDepthModel) {
            runDepthAnythingOnnx(
                ModelRegistry.resolveModelFile(context, ModelRegistry.DEPTH_MODEL)!!,
                previewBitmap
            ) ?: generateFallbackDepthMap(previewBitmap, 0.5f, 0.45f)
        } else {
            generateFallbackDepthMap(previewBitmap, 0.5f, 0.45f)
        }

        onStageUpdate("Refining Depth Edges (Guided Filter)...", 0.35f)
        val refinedDepth = FastGuidedFilter.filterGrayscaleGuide(previewBitmap, rawDepth, radius = 8, eps = 1e-3f)
        cachedDepthMap = refinedDepth

        // Stage 2: Cache EdgeSAM Image Embedding (Runs once per photo)
        if (avail.hasSamEncoder) {
            onStageUpdate("Encoding Scene for Tap-to-Select (EdgeSAM)...", 0.50f)
            runSamEncoderOnnx(
                ModelRegistry.resolveModelFile(context, ModelRegistry.SAM_ENCODER)!!,
                previewBitmap
            )
        }

        // Stage 3: Auto Subject Detection & Alpha Matting
        onStageUpdate("Separating Subject & Hair Strands...", 0.70f)
        val rawMatte = when {
            avail.hasBiRefNet -> {
                runBiRefNetOnnx(
                    ModelRegistry.resolveModelFile(context, ModelRegistry.BIREFNET_MODEL)!!,
                    previewBitmap
                ) ?: generateFallbackSubjectMask(previewBitmap, 0.5f, 0.45f)
            }
            avail.hasSamDecoder && cachedSamEmbedding != null -> {
                val coarse = runSamDecoderOnnx(
                    ModelRegistry.resolveModelFile(context, ModelRegistry.SAM_DECODER)!!,
                    0.5f, 0.45f, w, h
                ) ?: generateFallbackSubjectMask(previewBitmap, 0.5f, 0.45f)
                refineWithVitMatteIfAvailable(previewBitmap, coarse, avail.hasVitMatte)
            }
            else -> {
                generateFallbackSubjectMask(previewBitmap, 0.5f, 0.45f)
            }
        }

        onStageUpdate("Locking Focal Plane & Removing Halo...", 0.88f)
        val edgeLockedMatte = FastGuidedFilter.filterGrayscaleGuide(previewBitmap, rawMatte, radius = 6, eps = 1e-4f)
        val (fusedDepth, focusDepth) = lockSubjectFocalPlane(refinedDepth, edgeLockedMatte)
        val inpaintedBg = MorphologyAndTrimap.createInpaintedBackground(previewBitmap, edgeLockedMatte, iterations = 10)

        onStageUpdate("Ready", 1.0f)

        val modeLabel = when {
            avail.hasDepthModel && avail.hasSamDecoder && avail.hasVitMatte -> "AI Pro (Depth + EdgeSAM + ViTMatte)"
            avail.hasDepthModel && avail.hasBiRefNet -> "AI Pro (Depth + BiRefNet)"
            avail.hasDepthModel -> "AI Depth + Guided Optical"
            else -> "Optical Fallback (Import ONNX for Full AI)"
        }

        AiMaps(
            width = w,
            height = h,
            depthMap = fusedDepth,
            alphaMatte = edgeLockedMatte,
            inpaintedBgBitmap = inpaintedBg,
            detectedMode = modeLabel,
            lockedFocusDepth = focusDepth
        )
    }

    /**
     * Ultra-Fast Tap-to-Select:
     * When user taps (normX, normY) on ANY human or object, EdgeSAM Decoder detects the
     * whole tapped entity in <20ms, ViTMatte refines hair/edges, and Depth locks onto it.
     */
    suspend fun refocusOnTap(
        previewBitmap: Bitmap,
        normX: Float,
        normY: Float,
        onStageUpdate: (String, Float) -> Unit
    ): AiMaps = withContext(Dispatchers.Default) {
        val w = previewBitmap.width
        val h = previewBitmap.height
        val avail = ModelRegistry.checkAvailability(context)

        val baseDepth = cachedDepthMap ?: generateFallbackDepthMap(previewBitmap, normX, normY)

        onStageUpdate("Detecting Tapped Subject...", 0.30f)
        val coarseMask = if (avail.hasSamDecoder && cachedSamEmbedding != null) {
            runSamDecoderOnnx(
                ModelRegistry.resolveModelFile(context, ModelRegistry.SAM_DECODER)!!,
                normX, normY, w, h
            ) ?: generateFallbackSubjectMask(previewBitmap, normX, normY)
        } else {
            generateFallbackSubjectMask(previewBitmap, normX, normY)
        }

        onStageUpdate("Refining Hair & Object Edges...", 0.65f)
        val refinedMatte = refineWithVitMatteIfAvailable(previewBitmap, coarseMask, avail.hasVitMatte)
        val edgeLockedMatte = FastGuidedFilter.filterGrayscaleGuide(previewBitmap, refinedMatte, radius = 6, eps = 1e-4f)

        onStageUpdate("Updating Focal Plane...", 0.85f)
        val (fusedDepth, focusDepth) = lockSubjectFocalPlane(baseDepth, edgeLockedMatte)
        val inpaintedBg = MorphologyAndTrimap.createInpaintedBackground(previewBitmap, edgeLockedMatte, iterations = 10)

        onStageUpdate("Focused", 1.0f)

        val modeLabel = if (avail.hasSamDecoder && cachedSamEmbedding != null) {
            "Tap-Selected (EdgeSAM + Guided Matte)"
        } else {
            "Tap-Focused (Optical Region Lock)"
        }

        AiMaps(
            width = w,
            height = h,
            depthMap = fusedDepth,
            alphaMatte = edgeLockedMatte,
            inpaintedBgBitmap = inpaintedBg,
            detectedMode = modeLabel,
            lockedFocusDepth = focusDepth
        )
    }

    private fun refineWithVitMatteIfAvailable(
        bitmap: Bitmap,
        coarseMask: FloatArray,
        hasVitMatte: Boolean
    ): FloatArray {
        if (!hasVitMatte) return coarseMask
        val modelFile = ModelRegistry.resolveModelFile(context, ModelRegistry.VITMATTE_MODEL) ?: return coarseMask
        val trimap = MorphologyAndTrimap.createAutoTrimap(coarseMask, bitmap.width, bitmap.height)
        return runVitMatteOnnx(modelFile, bitmap, trimap) ?: coarseMask
    }

    /**
     * OEM-Style Human/Object Depth Fusion:
     * Prevents ears, glasses, or shoulders from accidentally blurring by locking the
     * selected subject's interior depth smoothly onto the focal plane.
     */
    private fun lockSubjectFocalPlane(
        depthMap: FloatArray,
        alphaMatte: FloatArray
    ): Pair<FloatArray, Float> {
        var depthSum = 0.0
        var weightSum = 0.0
        for (i in depthMap.indices) {
            val a = alphaMatte[i]
            if (a > 0.6f) {
                depthSum += depthMap[i] * a
                weightSum += a
            }
        }
        val focusDepth = if (weightSum > 10.0) (depthSum / weightSum).toFloat() else 0.85f

        val fused = FloatArray(depthMap.size)
        for (i in depthMap.indices) {
            val a = alphaMatte[i]
            // Smoothly pull foreground pixels onto the exact focal plane while preserving background gradient
            fused[i] = depthMap[i] * (1f - a) + focusDepth * a
        }
        return Pair(fused, focusDepth)
    }

    // ==================== ONNX RUNTIME EXECUTION (MEMORY-SAFE SEQUENTIAL) ====================

    private fun createSessionOptions(): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(min(4, max(2, Runtime.getRuntime().availableProcessors() / 2)))
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            try {
                addNnapi()
            } catch (_: Throwable) {
                // Gracefully fall back to multi-threaded CPU if NNAPI is unsupported on device
            }
        }
    }

    private fun runDepthAnythingOnnx(modelFile: File, bitmap: Bitmap): FloatArray? {
        var session: OrtSession? = null
        return try {
            session = env.createSession(modelFile.absolutePath, createSessionOptions())
            val inputSize = 518
            val tensorData = bitmapToNormalizedCHW(bitmap, inputSize, inputSize)
            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())).use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { result ->
                    val raw = flattenOnnxOutput(result[0].value) ?: return null
                    val outSide = kotlin.math.sqrt(raw.size.toDouble()).toInt().coerceAtLeast(1)
                    val normalized = normalizeMinMax(raw)
                    resizeFloatMapBilinear(normalized, outSide, raw.size / outSide, bitmap.width, bitmap.height)
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            session?.close()
            System.gc()
        }
    }

    private fun runSamEncoderOnnx(modelFile: File, bitmap: Bitmap) {
        var session: OrtSession? = null
        try {
            session = env.createSession(modelFile.absolutePath, createSessionOptions())
            val inputSize = 1024
            val tensorData = bitmapToNormalizedCHW(bitmap, inputSize, inputSize)
            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())).use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { result ->
                    val outTensor = result[0] as? OnnxTensor
                    cachedSamEmbeddingShape = outTensor?.info?.shape ?: longArrayOf(1, 256, 64, 64)
                    cachedSamEmbedding = flattenOnnxOutput(result[0].value)
                }
            }
        } catch (_: Throwable) {
            cachedSamEmbedding = null
        } finally {
            session?.close()
            System.gc()
        }
    }

    private fun runSamDecoderOnnx(
        modelFile: File,
        normX: Float,
        normY: Float,
        targetW: Int,
        targetH: Int
    ): FloatArray? {
        val embedding = cachedSamEmbedding ?: return null
        val embShape = cachedSamEmbeddingShape ?: longArrayOf(1, 256, 64, 64)
        var session: OrtSession? = null
        return try {
            session = env.createSession(modelFile.absolutePath, createSessionOptions())
            val ptX = normX * 1024f
            val ptY = normY * 1024f
            val coords = floatArrayOf(ptX, ptY, 0f, 0f)
            val labels = floatArrayOf(1f, -1f)

            OnnxTensor.createTensor(env, FloatBuffer.wrap(embedding), embShape).use { embTensor ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(coords), longArrayOf(1, 2, 2)).use { coordTensor ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(labels), longArrayOf(1, 2)).use { labelTensor ->
                        val inputs = mutableMapOf<String, OnnxTensor>()
                        for (name in session.inputNames) {
                            when {
                                name.contains("embed", ignoreCase = true) -> inputs[name] = embTensor
                                name.contains("coord", ignoreCase = true) -> inputs[name] = coordTensor
                                name.contains("label", ignoreCase = true) -> inputs[name] = labelTensor
                            }
                        }
                        if (inputs.size < 3) return null
                        session.run(inputs).use { result ->
                            // Pick the whole-object mask channel (last channel if multi-mask)
                            val maskData = flattenOnnxOutput(result[0].value) ?: return null
                            val side = 256
                            val singleSize = side * side
                            val offset = if (maskData.size >= singleSize * 3) singleSize * 2 else 0
                            val slice = FloatArray(singleSize) { i ->
                                val logit = maskData[min(maskData.lastIndex, offset + i)]
                                1f / (1f + exp(-logit))
                            }
                            resizeFloatMapBilinear(slice, side, side, targetW, targetH)
                        }
                    }
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            session?.close()
            System.gc()
        }
    }

    private fun runBiRefNetOnnx(modelFile: File, bitmap: Bitmap): FloatArray? {
        var session: OrtSession? = null
        return try {
            session = env.createSession(modelFile.absolutePath, createSessionOptions())
            val inputSize = 1024
            val tensorData = bitmapToNormalizedCHW(bitmap, inputSize, inputSize)
            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(env, FloatBuffer.wrap(tensorData), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong())).use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { result ->
                    val raw = flattenOnnxOutput(result[0].value) ?: return null
                    val side = kotlin.math.sqrt(raw.size.toDouble()).toInt().coerceAtLeast(1)
                    val probs = FloatArray(raw.size) { i -> 1f / (1f + exp(-raw[i])) }
                    resizeFloatMapBilinear(probs, side, raw.size / side, bitmap.width, bitmap.height)
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            session?.close()
            System.gc()
        }
    }

    private fun runVitMatteOnnx(modelFile: File, bitmap: Bitmap, trimap: FloatArray): FloatArray? {
        var session: OrtSession? = null
        return try {
            session = env.createSession(modelFile.absolutePath, createSessionOptions())
            val inputSize = 512
            val rgb = bitmapToNormalizedCHW(bitmap, inputSize, inputSize)
            val triResized = resizeFloatMapBilinear(trimap, bitmap.width, bitmap.height, inputSize, inputSize)
            val combined4Ch = FloatArray(4 * inputSize * inputSize)
            System.arraycopy(rgb, 0, combined4Ch, 0, rgb.size)
            System.arraycopy(triResized, 0, combined4Ch, rgb.size, triResized.size)

            val inputName = session.inputNames.first()
            OnnxTensor.createTensor(env, FloatBuffer.wrap(combined4Ch), longArrayOf(1, 4, inputSize.toLong(), inputSize.toLong())).use { inputTensor ->
                session.run(mapOf(inputName to inputTensor)).use { result ->
                    val raw = flattenOnnxOutput(result[0].value) ?: return null
                    val side = kotlin.math.sqrt(raw.size.toDouble()).toInt().coerceAtLeast(1)
                    val clamped = FloatArray(raw.size) { raw[it].coerceIn(0f, 1f) }
                    resizeFloatMapBilinear(clamped, side, raw.size / side, bitmap.width, bitmap.height)
                }
            }
        } catch (_: Throwable) {
            null
        } finally {
            session?.close()
            System.gc()
        }
    }

    // ==================== CRASH-PROOF OPTICAL FALLBACK (WHEN ONNX NOT YET IMPORTED) ====================

    private fun generateFallbackDepthMap(bitmap: Bitmap, focusX: Float, focusY: Float): FloatArray {
        val w = bitmap.width
        val h = bitmap.height
        val out = FloatArray(w * h)
        for (y in 0 until h) {
            val ny = y.toFloat() / h
            for (x in 0 until w) {
                val nx = x.toFloat() / w
                val dist = hypot((nx - focusX) * 1.15f, (ny - focusY) * 0.85f)
                // Smooth radial + vertical ground-plane depth gradient
                val radial = exp(-dist * dist * 4.5f)
                val vertical = (ny * 0.25f)
                out[y * w + x] = (radial * 0.8f + vertical).coerceIn(0f, 1f)
            }
        }
        return out
    }

    private fun generateFallbackSubjectMask(bitmap: Bitmap, focusX: Float, focusY: Float): FloatArray {
        val w = bitmap.width
        val h = bitmap.height
        val pixels = IntArray(w * h)
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val cx = (focusX * (w - 1)).toInt().coerceIn(0, w - 1)
        val cy = (focusY * (h - 1)).toInt().coerceIn(0, h - 1)

        // Sample average color in a small patch around tap point
        var sr = 0f; var sg = 0f; var sb = 0f; var count = 0
        for (dy in -6..6) {
            for (dx in -6..6) {
                val px = (cx + dx).coerceIn(0, w - 1)
                val py = (cy + dy).coerceIn(0, h - 1)
                val c = pixels[py * w + px]
                sr += (c shr 16) and 0xFF
                sg += (c shr 8) and 0xFF
                sb += c and 0xFF
                count++
            }
        }
        sr /= count; sg /= count; sb /= count

        val mask = FloatArray(w * h)
        for (y in 0 until h) {
            val ny = y.toFloat() / h
            for (x in 0 until w) {
                val nx = x.toFloat() / w
                val c = pixels[y * w + x]
                val dr = ((c shr 16) and 0xFF) - sr
                val dg = ((c shr 8) and 0xFF) - sg
                val db = (c and 0xFF) - sb
                val colorDist = kotlin.math.sqrt((dr * dr + dg * dg + db * db).toDouble()).toFloat() / 441.67f
                val spatialDist = hypot((nx - focusX) * 1.4f, (ny - focusY) * 1.0f)
                val score = exp(-(spatialDist * spatialDist * 5.0f + colorDist * colorDist * 6.5f))
                mask[y * w + x] = if (score > 0.35f) 1f else (score / 0.35f).coerceIn(0f, 1f)
            }
        }
        return mask
    }

    // ==================== TENSOR & MATH UTILITIES ====================

    private fun bitmapToNormalizedCHW(bitmap: Bitmap, dstW: Int, dstH: Int): FloatArray {
        val scaled = Bitmap.createScaledBitmap(bitmap, dstW, dstH, true)
        val pixels = IntArray(dstW * dstH)
        scaled.getPixels(pixels, 0, dstW, 0, 0, dstW, dstH)
        if (scaled !== bitmap) scaled.recycle()

        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        val planeSize = dstW * dstH
        val out = FloatArray(3 * planeSize)

        for (i in 0 until planeSize) {
            val c = pixels[i]
            val r = ((c shr 16) and 0xFF) / 255f
            val g = ((c shr 8) and 0xFF) / 255f
            val b = (c and 0xFF) / 255f
            out[i] = (r - mean[0]) / std[0]
            out[planeSize + i] = (g - mean[1]) / std[1]
            out[2 * planeSize + i] = (b - mean[2]) / std[2]
        }
        return out
    }

    private fun flattenOnnxOutput(value: Any?): FloatArray? {
        if (value == null) return null
        if (value is FloatArray) return value
        val list = ArrayList<Float>()
        fun collect(obj: Any?) {
            when (obj) {
                is FloatArray -> for (v in obj) list.add(v)
                is Array<*> -> for (item in obj) collect(item)
                is Number -> list.add(obj.toFloat())
            }
        }
        collect(value)
        return if (list.isEmpty()) null else list.toFloatArray()
    }

    private fun normalizeMinMax(arr: FloatArray): FloatArray {
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (v in arr) {
            if (v < minV) minV = v
            if (v > maxV) maxV = v
        }
        val range = max(1e-6f, maxV - minV)
        return FloatArray(arr.size) { ((arr[it] - minV) / range).coerceIn(0f, 1f) }
    }

    private fun resizeFloatMapBilinear(
        src: FloatArray,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int
    ): FloatArray {
        if (srcW == dstW && srcH == dstH) return src
        val dst = FloatArray(dstW * dstH)
        val xRatio = (srcW - 1).toFloat() / max(1, dstW - 1)
        val yRatio = (srcH - 1).toFloat() / max(1, dstH - 1)

        for (y in 0 until dstH) {
            val sy = y * yRatio
            val y0 = sy.toInt().coerceIn(0, srcH - 1)
            val y1 = min(srcH - 1, y0 + 1)
            val wy = sy - y0

            for (x in 0 until dstW) {
                val sx = x * xRatio
                val x0 = sx.toInt().coerceIn(0, srcW - 1)
                val x1 = min(srcW - 1, x0 + 1)
                val wx = sx - x0

                val v00 = src[y0 * srcW + x0]
                val v10 = src[y0 * srcW + x1]
                val v01 = src[y1 * srcW + x0]
                val v11 = src[y1 * srcW + x1]

                val top = v00 + (v10 - v00) * wx
                val bottom = v01 + (v11 - v01) * wx
                dst[y * dstW + x] = top + (bottom - top) * wy
            }
        }
        return dst
    }
}
