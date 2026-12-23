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
    assetName: String = "midas_small_256_fp16.tflite"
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
                try { setUseXNNPACK(true) } catch (_: Throwable) {}
            }
            interpreter = Interpreter(mapped, opts)
        }

        val interp = checkNotNull(interpreter) { "Depth interpreter failed to initialize" }
        interp.allocateTensors()

        val inTensor = interp.getInputTensor(0)
        inputShape = inTensor.shape().copyOf()
        inputType = inTensor.dataType()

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
            if (scaled !== bitmap) scaled.recycle()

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

    private fun trimmedMean(values: MutableList<Double>): Double {
        if (values.isEmpty()) return 0.0
        values.sort()
        val trim = (values.size * 0.15).toInt()
        val start = trim.coerceAtMost(values.size - 1)
        val end = (values.size - trim).coerceAtLeast(start + 1)
        var sum = 0.0
        for (i in start until end) sum += values[i]
        return sum / (end - start)
    }

    private fun computeClearLaneFromOutput(outBuffer: ByteBuffer): ClearLane {
        val h = when (outputShape.size) {
            3, 4 -> outputShape[1]
            2 -> outputShape[0]
            else -> return ClearLane.CENTER
        }
        val w = when (outputShape.size) {
            3, 4 -> outputShape[2]
            2 -> outputShape[1]
            else -> return ClearLane.CENTER
        }
        if (h <= 0 || w <= 0) return ClearLane.CENTER

        // Lower-middle walking band (ignores sky/ceiling, captures floor & torso obstacles)
        val yStart = (h * 0.40f).toInt().coerceIn(0, h - 1)
        val yEnd = (h * 0.88f).toInt().coerceIn(yStart + 1, h)
        val stepY = maxOf(1, (yEnd - yStart) / 28)
        val stepX = maxOf(1, w / 48)

        val leftVals = ArrayList<Double>()
        val centerVals = ArrayList<Double>()
        val rightVals = ArrayList<Double>()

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
                    x < w / 3 -> leftVals.add(v)
                    x < (2 * w) / 3 -> centerVals.add(v)
                    else -> rightVals.add(v)
                }
            }
        }

        val leftAvg = trimmedMean(leftVals)
        val centerAvg = trimmedMean(centerVals)
        val rightAvg = trimmedMean(rightVals)

        // Check overall spread so uniform/flat frames don't trigger random turns
        val maxAll = maxOf(leftAvg, centerAvg, rightAvg)
        val minAll = minOf(leftAvg, centerAvg, rightAvg)
        if (maxAll - minAll < 1e-4) return ClearLane.CENTER

        // MiDaS outputs relative inverse depth (higher = closer, lower = farther/clearer)
        val closeRatio = (maxAll - minAll) / maxOf(maxAll, 1e-4)
        return when {
            // Very tight/close spread across center and both sides
            centerAvg >= leftAvg * 1.10 && centerAvg >= rightAvg * 1.10 && closeRatio > 0.14 ->
                if (leftAvg < rightAvg) ClearLane.LEFT else ClearLane.RIGHT
            leftAvg < centerAvg * 0.88 && leftAvg <= rightAvg -> ClearLane.LEFT
            rightAvg < centerAvg * 0.88 && rightAvg < leftAvg -> ClearLane.RIGHT
            centerAvg > leftAvg * 1.25 && centerAvg > rightAvg * 1.25 -> ClearLane.BLOCKED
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