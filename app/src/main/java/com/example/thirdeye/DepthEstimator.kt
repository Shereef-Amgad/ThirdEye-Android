package com.example.thirdeye

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

enum class ClearLane {
    LEFT,
    CENTER,
    RIGHT,
    BLOCKED
}

class DepthEstimator(
    context: Context,
    assetName: String = "depth_anything_v2_small.tflite"
) : AutoCloseable {

    private var interpreter: Interpreter? = null
    @Volatile private var closed = false

    private val inputShape: IntArray
    private val inputType: DataType
    private val inputBuffer: ByteBuffer
    private val isNchw: Boolean
    private val inputHeight: Int
    private val inputWidth: Int

    private val outputShape: IntArray
    private val outputType: DataType

    init {
        val afd = context.assets.openFd(assetName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            val mapped = fis.channel.map(
                FileChannel.MapMode.READ_ONLY,
                afd.startOffset,
                afd.declaredLength
            )
            val opts = Interpreter.Options().apply {
                numThreads = 2
                try {
                    setUseXNNPACK(true)
                } catch (_: Throwable) {
                }
            }
            interpreter = Interpreter(mapped, opts)
        }

        val interp = checkNotNull(interpreter) { "Depth interpreter failed to initialize" }
        interp.allocateTensors()

        val inTensor = interp.getInputTensor(0)
        inputShape = inTensor.shape().copyOf()
        inputType = inTensor.dataType()

        // Support both NCHW [1, 3, H, W] and NHWC [1, H, W, 3]
        if (inputShape.size == 4 && inputShape[1] == 3) {
            isNchw = true
            inputHeight = inputShape[2]
            inputWidth = inputShape[3]
        } else if (inputShape.size == 4 && inputShape[3] == 3) {
            isNchw = false
            inputHeight = inputShape[1]
            inputWidth = inputShape[2]
        } else {
            throw IllegalStateException("Unexpected depth input shape: ${inputShape.contentToString()}")
        }

        val outTensor = interp.getOutputTensor(0)
        outputShape = outTensor.shape().copyOf()
        outputType = outTensor.dataType()

        val bytesPerElem = typeSizeBytes(inputType)
        val totalElements = inputShape.fold(1) { acc, v -> acc * v }
        inputBuffer = ByteBuffer.allocateDirect(totalElements * bytesPerElem)
            .order(ByteOrder.nativeOrder())

        Log.i(
            "ThirdEye",
            "DepthEstimator init: in=${inputShape.contentToString()} ($inputType, nchw=$isNchw), " +
                "out=${outputShape.contentToString()} ($outputType)"
        )
    }

    fun findClearLane(bitmap: Bitmap): ClearLane {
        if (closed) return ClearLane.CENTER
        val interp = interpreter ?: return ClearLane.CENTER

        return try {
            val scaled = if (bitmap.width == inputWidth && bitmap.height == inputHeight) {
                bitmap
            } else {
                Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
            }

            fillInputBuffer(scaled)
            if (scaled !== bitmap) {
                scaled.recycle()
            }

            val outBuffer = allocateOutputBuffer()
            synchronized(interp) {
                if (closed) return ClearLane.CENTER
                interp.run(inputBuffer, outBuffer)
            }

            outBuffer.rewind()
            computeClearLaneFromOutput(outBuffer)
        } catch (t: Throwable) {
            Log.e("ThirdEye", "Depth findClearLane failed", t)
            throw t
        }
    }

    private fun fillInputBuffer(bitmap: Bitmap) {
        val pixels = IntArray(inputWidth * inputHeight)
        bitmap.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)

        inputBuffer.clear()
        val planeSize = inputWidth * inputHeight

        when (inputType) {
            DataType.FLOAT32 -> {
                if (isNchw) {
                    val gOffset = planeSize * 4
                    val bOffset = planeSize * 8
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.putFloat(i * 4, ((px shr 16) and 0xFF) / 255f)
                        inputBuffer.putFloat(gOffset + i * 4, ((px shr 8) and 0xFF) / 255f)
                        inputBuffer.putFloat(bOffset + i * 4, (px and 0xFF) / 255f)
                    }
                    inputBuffer.position(planeSize * 12)
                } else {
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.putFloat(((px shr 16) and 0xFF) / 255f)
                        inputBuffer.putFloat(((px shr 8) and 0xFF) / 255f)
                        inputBuffer.putFloat((px and 0xFF) / 255f)
                    }
                }
            }
            DataType.UINT8 -> {
                if (isNchw) {
                    val gOffset = planeSize
                    val bOffset = planeSize * 2
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.put(i, ((px shr 16) and 0xFF).toByte())
                        inputBuffer.put(gOffset + i, ((px shr 8) and 0xFF).toByte())
                        inputBuffer.put(bOffset + i, (px and 0xFF).toByte())
                    }
                    inputBuffer.position(planeSize * 3)
                } else {
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.put(((px shr 16) and 0xFF).toByte())
                        inputBuffer.put(((px shr 8) and 0xFF).toByte())
                        inputBuffer.put((px and 0xFF).toByte())
                    }
                }
            }
            DataType.INT8 -> {
                if (isNchw) {
                    val gOffset = planeSize
                    val bOffset = planeSize * 2
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.put(i, (((px shr 16) and 0xFF) - 128).toByte())
                        inputBuffer.put(gOffset + i, (((px shr 8) and 0xFF) - 128).toByte())
                        inputBuffer.put(bOffset + i, ((px and 0xFF) - 128).toByte())
                    }
                    inputBuffer.position(planeSize * 3)
                } else {
                    for (i in 0 until planeSize) {
                        val px = pixels[i]
                        inputBuffer.put((((px shr 16) and 0xFF) - 128).toByte())
                        inputBuffer.put((((px shr 8) and 0xFF) - 128).toByte())
                        inputBuffer.put(((px and 0xFF) - 128).toByte())
                    }
                }
            }
            else -> throw IllegalStateException("Unsupported depth input DataType: $inputType")
        }
        inputBuffer.rewind()
    }

    private fun allocateOutputBuffer(): ByteBuffer {
        val elems = outputShape.fold(1) { acc, v -> acc * v }
        return ByteBuffer.allocateDirect(elems * typeSizeBytes(outputType))
            .order(ByteOrder.nativeOrder())
    }

    private fun computeClearLaneFromOutput(outBuffer: ByteBuffer): ClearLane {
        val h = when (outputShape.size) {
            3 -> outputShape[1]
            4 -> outputShape[1]
            2 -> outputShape[0]
            else -> return ClearLane.CENTER
        }
        val w = when (outputShape.size) {
            3 -> outputShape[2]
            4 -> outputShape[2]
            2 -> outputShape[1]
            else -> return ClearLane.CENTER
        }
        if (h <= 0 || w <= 0) return ClearLane.CENTER

        // Sample the lower-middle walking band (avoiding top sky/ceiling)
        val yStart = (h * 0.45f).toInt().coerceIn(0, h - 1)
        val yEnd = (h * 0.90f).toInt().coerceIn(yStart + 1, h)
        val stepY = maxOf(1, (yEnd - yStart) / 24)
        val stepX = maxOf(1, w / 48)

        var leftSum = 0.0; var leftCnt = 0
        var centerSum = 0.0; var centerCnt = 0
        var rightSum = 0.0; var rightCnt = 0

        val floatView = if (outputType == DataType.FLOAT32) outBuffer.asFloatBuffer() else null

        for (y in yStart until yEnd step stepY) {
            val rowBase = y * w
            for (x in 0 until w step stepX) {
                val idx = rowBase + x
                val v = when (outputType) {
                    DataType.FLOAT32 -> floatView?.get(idx)?.toDouble() ?: 0.0
                    DataType.UINT8 -> (outBuffer.get(idx).toInt() and 0xFF).toDouble()
                    DataType.INT8 -> outBuffer.get(idx).toDouble()
                    else -> 0.0
                }
                if (!v.isFinite()) continue
                when {
                    x < w / 3 -> { leftSum += v; leftCnt++ }
                    x < (2 * w) / 3 -> { centerSum += v; centerCnt++ }
                    else -> { rightSum += v; rightCnt++ }
                }
            }
        }

        val leftAvg = if (leftCnt > 0) leftSum / leftCnt else 0.0
        val centerAvg = if (centerCnt > 0) centerSum / centerCnt else 0.0
        val rightAvg = if (rightCnt > 0) rightSum / rightCnt else 0.0

        // Depth Anything outputs relative inverse depth (higher = closer) or metric depth;
        // compare lane spread relative to center.
        val maxSide = maxOf(leftAvg, rightAvg)
        val minSide = minOf(leftAvg, rightAvg)
        if (maxSide - minSide < 1e-4) return ClearLane.CENTER

        // If center is notably higher than both sides, pick the lower side;
        // if sides are much clearer than center, return LEFT/RIGHT.
        return when {
            centerAvg > leftAvg * 1.12 && centerAvg > rightAvg * 1.12 ->
                if (leftAvg < rightAvg) ClearLane.LEFT else ClearLane.RIGHT
            leftAvg < centerAvg * 0.90 && leftAvg <= rightAvg -> ClearLane.LEFT
            rightAvg < centerAvg * 0.90 && rightAvg < leftAvg -> ClearLane.RIGHT
            else -> ClearLane.CENTER
        }
    }

    private fun typeSizeBytes(type: DataType): Int = when (type) {
        DataType.FLOAT32 -> 4
        DataType.INT32 -> 4
        DataType.UINT8, DataType.INT8 -> 1
        else -> 4
    }

    override fun close() {
        closed = true
        synchronized(interpreter ?: Any()) {
            try {
                interpreter?.close()
            } catch (_: Throwable) {
            } finally {
                interpreter = null
            }
        }
    }
}