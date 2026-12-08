package com.sarotech.luminabokeh.ai

import android.graphics.Bitmap
import kotlin.math.max
import kotlin.math.min

/**
 * Pure Kotlin Morphological Operations for:
 * 1. Auto-Trimap generation (feeding EdgeSAM binary masks into ViTMatte-S for hair separation)
 * 2. Edge-Aware Background Inpainting (pushing background colors behind subject edges to eliminate Halo)
 */
object MorphologyAndTrimap {

    /**
     * Generates a Trimap [0.0 = definite BG, 0.5 = unknown hair/edge band, 1.0 = definite FG]
     */
    fun createAutoTrimap(
        binaryMask: FloatArray,
        width: Int,
        height: Int,
        erodeRadius: Int = 10,
        dilateRadius: Int = 14
    ): FloatArray {
        val eroded = erode(binaryMask, width, height, erodeRadius)
        val dilated = dilate(binaryMask, width, height, dilateRadius)
        val out = FloatArray(width * height)
        for (i in out.indices) {
            out[i] = when {
                eroded[i] > 0.85f -> 1.0f
                dilated[i] < 0.15f -> 0.0f
                else -> 0.5f
            }
        }
        return out
    }

    /**
     * Eliminates Foreground-to-Background Color Bleed (Halo Effect) by dilating background
     * pixel colors inward across the subject boundary before GPU optical bokeh is computed.
     */
    fun createInpaintedBackground(
        sourceBitmap: Bitmap,
        alphaMatte: FloatArray,
        iterations: Int = 12
    ): Bitmap {
        val w = sourceBitmap.width
        val h = sourceBitmap.height
        val n = w * h
        val pixels = IntArray(n)
        sourceBitmap.getPixels(pixels, 0, w, 0, 0, w, h)

        val rBuf = FloatArray(n)
        val gBuf = FloatArray(n)
        val bBuf = FloatArray(n)
        val valid = FloatArray(n)

        for (i in 0 until n) {
            val c = pixels[i]
            rBuf[i] = ((c shr 16) and 0xFF).toFloat()
            gBuf[i] = ((c shr 8) and 0xFF).toFloat()
            bBuf[i] = (c and 0xFF).toFloat()
            // Pixels strictly in the background are valid color sources
            valid[i] = if (alphaMatte[i] < 0.25f) 1.0f else 0.0f
        }

        val rNext = rBuf.copyOf()
        val gNext = gBuf.copyOf()
        val bNext = bBuf.copyOf()
        val vNext = valid.copyOf()

        // Iterative 4-neighbor diffusion pushes clean background colors behind subject silhouette
        for (iter in 0 until iterations) {
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val idx = row + x
                    if (valid[idx] < 0.5f) {
                        var wSum = 0f
                        var rs = 0f
                        var gs = 0f
                        var bs = 0f

                        val n1 = idx - 1
                        val n2 = idx + 1
                        val n3 = idx - w
                        val n4 = idx + w

                        if (valid[n1] > 0.5f) { rs += rBuf[n1]; gs += gBuf[n1]; bs += bBuf[n1]; wSum += 1f }
                        if (valid[n2] > 0.5f) { rs += rBuf[n2]; gs += gBuf[n2]; bs += bBuf[n2]; wSum += 1f }
                        if (valid[n3] > 0.5f) { rs += rBuf[n3]; gs += gBuf[n3]; bs += bBuf[n3]; wSum += 1f }
                        if (valid[n4] > 0.5f) { rs += rBuf[n4]; gs += gBuf[n4]; bs += bBuf[n4]; wSum += 1f }

                        if (wSum > 0f) {
                            rNext[idx] = rs / wSum
                            gNext[idx] = gs / wSum
                            bNext[idx] = bs / wSum
                            vNext[idx] = 1.0f
                        }
                    }
                }
            }
            System.arraycopy(rNext, 0, rBuf, 0, n)
            System.arraycopy(gNext, 0, gBuf, 0, n)
            System.arraycopy(bNext, 0, bBuf, 0, n)
            System.arraycopy(vNext, 0, valid, 0, n)
        }

        val outPixels = IntArray(n) { i ->
            val r = rBuf[i].toInt().coerceIn(0, 255)
            val g = gBuf[i].toInt().coerceIn(0, 255)
            val b = bBuf[i].toInt().coerceIn(0, 255)
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        return Bitmap.createBitmap(outPixels, w, h, Bitmap.Config.ARGB_8888)
    }

    private fun erode(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val temp = FloatArray(w * h)
        val dst = FloatArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var m = 1f
                val l = max(0, x - radius)
                val r = min(w - 1, x + radius)
                for (k in l..r) {
                    val v = src[row + k]
                    if (v < m) m = v
                }
                temp[row + x] = m
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                var m = 1f
                val t = max(0, y - radius)
                val b = min(h - 1, y + radius)
                for (k in t..b) {
                    val v = temp[k * w + x]
                    if (v < m) m = v
                }
                dst[y * w + x] = m
            }
        }
        return dst
    }

    private fun dilate(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val temp = FloatArray(w * h)
        val dst = FloatArray(w * h)
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                var m = 0f
                val l = max(0, x - radius)
                val r = min(w - 1, x + radius)
                for (k in l..r) {
                    val v = src[row + k]
                    if (v > m) m = v
                }
                temp[row + x] = m
            }
        }
        for (x in 0 until w) {
            for (y in 0 until h) {
                var m = 0f
                val t = max(0, y - radius)
                val b = min(h - 1, y + radius)
                for (k in t..b) {
                    val v = temp[k * w + x]
                    if (v > m) m = v
                }
                dst[y * w + x] = m
            }
        }
        return dst
    }
}
