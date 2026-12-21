package com.example.thirdeye

import android.content.Context
import android.graphics.Bitmap
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

enum class ClearLane { LEFT, CENTER, RIGHT, BLOCKED }

class DepthEstimator(context: Context, modelName: String = "depth_anything_v2_small_wi8_afp32.tflite") {
    private val inW = 686
    private val inH = 518
    private val interpreter: Interpreter
    private val inputBuffer: ByteBuffer
    private val outputMap = Array(1) { Array(inH) { FloatArray(inW) } }

    // ImageNet normalization used by Depth Anything V2
    private val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val std  = floatArrayOf(0.229f, 0.224f, 0.225f)

    init {
        val fd = context.assets.openFd(modelName)
        val channel = FileInputStream(fd.fileDescriptor).channel
        val modelBuf = channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
        val opts = Interpreter.Options().apply { setNumThreads(4) }
        interpreter = Interpreter(modelBuf, opts)

        // [1, 3, 518, 686] float32 = 4 bytes per float
        inputBuffer = ByteBuffer.allocateDirect(4 * 3 * inH * inW).order(ByteOrder.nativeOrder())
    }

    /** Returns the clearest horizontal lane using the lower-middle vertical band. */
    fun findClearLane(bitmap: Bitmap): ClearLane {
        val scaled = Bitmap.createScaledBitmap(bitmap, inW, inH, true)
        val pixels = IntArray(inW * inH)
        scaled.getPixels(pixels, 0, inW, 0, 0, inW, inH)

        inputBuffer.rewind()
        val channelSize = inW * inH
        val rPlane = FloatArray(channelSize)
        val gPlane = FloatArray(channelSize)
        val bPlane = FloatArray(channelSize)

        for (i in 0 until channelSize) {
            val p = pixels[i]
            rPlane[i] = (((p shr 16) and 0xFF) / 255f - mean[0]) / std[0]
            gPlane[i] = (((p shr 8)  and 0xFF) / 255f - mean[1]) / std[1]
            bPlane[i] = (((p)        and 0xFF) / 255f - mean[2]) / std[2]
        }
        // NCHW layout
        for (v in rPlane) inputBuffer.putFloat(v)
        for (v in gPlane) inputBuffer.putFloat(v)
        for (v in bPlane) inputBuffer.putFloat(v)

        interpreter.run(inputBuffer, outputMap)
        val depth = outputMap[0]

        // Sample the chest/waist band (rows 30% to 80%) to ignore sky/ceiling and feet
        val yStart = (inH * 0.30f).toInt()
        val yEnd = (inH * 0.80f).toInt()
        val laneW = inW / 3

        val leftScore   = meanCloseness(depth, yStart, yEnd, 0, laneW)
        val centerScore = meanCloseness(depth, yStart, yEnd, laneW, laneW * 2)
        val rightScore  = meanCloseness(depth, yStart, yEnd, laneW * 2, inW)

        // Lower value = farther away / more open (if inverted on your export, flip min/max)
        val best = minOf(leftScore, centerScore, rightScore)
        val spread = maxOf(leftScore, centerScore, rightScore) - best
        if (spread < 0.08f) return ClearLane.CENTER // all lanes look roughly equal

        return when (best) {
            leftScore -> ClearLane.LEFT
            rightScore -> ClearLane.RIGHT
            else -> ClearLane.CENTER
        }
    }

    private fun meanCloseness(
        map: Array<FloatArray>,
        y0: Int, y1: Int,
        x0: Int, x1: Int
    ): Float {
        var sum = 0f
        var count = 0
        // Stride by 4 for fast CPU averaging
        for (y in y0 until y1 step 4) {
            val row = map[y]
            for (x in x0 until x1 step 4) {
                sum += row[x]
                count++
            }
        }
        return if (count > 0) sum / count else 0f
    }

    fun close() = interpreter.close()
}