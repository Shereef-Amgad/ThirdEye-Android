package com.example.thirdeye

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import android.speech.tts.TextToSpeech
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.ArrayDeque
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

data class Detection(
    val rectNorm: RectF, // normalized 0..1 in upright camera frame
    val areaFrac: Float,
    val zone: String,     // "left", "center", "right"
    val label: String,
    val conf: Float
)

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        val SERVICE_UUID: UUID = UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
        val DIST_UUID: UUID    = UUID.fromString("6e400002-b5a3-f393-e0a9-e50e24dcca9e")
        val BUTTON_UUID: UUID  = UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e")
        val CCCD_UUID: UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

        private const val MODEL_FILE = "yolov8n.tflite"
        private const val LABELS_FILE = "labels.txt"
        private const val IMG_SIZE = 416
        private const val NUM_CLASSES = 80
        private const val NUM_BOXES = 3549

        // Detection & warning settings
        private const val CONF_THRESHOLD = 0.40f
        private const val IOU_THRESHOLD = 0.45f
        private const val MIN_AREA_FRAC = 0.02f
        private const val CENTER_MIN_X = 0.28f
        private const val CENTER_MAX_X = 0.72f
        private const val CENTER_ALONE_MIN_AREA = 0.10f

        private const val CLOSE_DIST_CM = 150.0f
        private const val URGENT_CM = 80.0f
        private const val SPEAK_INTERVAL_MS = 5000L
        private const val CONFIRM_WINDOW = 4
        private const val CONFIRM_HITS = 3

        private const val BEEP_MAX_CM = 150.0f
        private const val BEEP_MIN_CM = 30.0f
        private const val BEEP_SLOW_MS = 700L
        private const val BEEP_FAST_MS = 160L
    }

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var hudText: TextView

    private val handler = Handler(Looper.getMainLooper())
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val audioExecutor = Executors.newSingleThreadExecutor()

    // BLE state
    private var btAdapter: BluetoothAdapter? = null
    private var gatt: BluetoothGatt? = null
    private var scanning = false
    private var connected = false
    private var active = false

    private var connectionState = "Waiting for permissions..."
    private var distanceCm: Float? = null
    private var distanceText = "-- cm"
    private var modeText = "Mode 1"

    // GPS state
    private var locationManager: LocationManager? = null
    private var gpsTracking = false
    private var currentLocation: Location? = null
    private var gpsText = "GPS: waiting..."

    // YOLO / TFLite state
    private var interpreter: Interpreter? = null
    private var labels: List<String> = emptyList()
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 3 * IMG_SIZE * IMG_SIZE).order(ByteOrder.nativeOrder())
    private val outputArray = Array(1) { Array(4 + NUM_CLASSES) { FloatArray(NUM_BOXES) } }
    private var latestDetections: List<Detection> = emptyList()
    private var inferMs: Float = 0f

    // TTS & Warning state (speaks every 5 seconds)
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val recentCenterHits = ArrayDeque<Boolean>()
    private var lastSpokenMs: Long = 0L
    private var lastBeepMs: Long = 0L

    private val locationListener = object : LocationListener {
        override fun onLocationChanged(location: Location) {
            currentLocation = location
            gpsText = String.format(
                Locale.US,
                "GPS: %.5f, %.5f (±%.0fm)",
                location.latitude,
                location.longitude,
                location.accuracy
            )
            updateHud()
        }

        @Deprecated("Deprecated in Android")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {
        }

        override fun onProviderEnabled(provider: String) {
        }

        override fun onProviderDisabled(provider: String) {
            if (currentLocation == null) {
                gpsText = "GPS: disabled"
                updateHud()
            }
        }
    }

    private val neededPermissions: Array<String>
        get() {
            val list = mutableListOf(
                Manifest.permission.CAMERA,
                Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION
            )
            if (Build.VERSION.SDK_INT >= 31) {
                list += Manifest.permission.BLUETOOTH_SCAN
                list += Manifest.permission.BLUETOOTH_CONNECT
            }
            if (Build.VERSION.SDK_INT >= 33) {
                list += Manifest.permission.POST_NOTIFICATIONS
            }
            return list.toTypedArray()
        }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            checkAndStart()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        overlayView = DetectionOverlayView(this).apply {
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
        }
        hudText = TextView(this).apply {
            textSize = 14f
            setTextColor(Color.WHITE)
            setBackgroundColor(0xBB111111.toInt())
            setPadding(24, 18, 24, 18)
            gravity = Gravity.START
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.TOP
            )
        }

        root.addView(previewView)
        root.addView(overlayView)
        root.addView(hudText)
        setContentView(root)

        tts = TextToSpeech(this, this)
        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        loadModelAndLabels()

        val manager = getSystemService(BLUETOOTH_SERVICE) as BluetoothManager
        btAdapter = manager.adapter
        permissionLauncher.launch(neededPermissions)
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val engine = tts
            val langResult = engine?.setLanguage(Locale.US)
            if (langResult == TextToSpeech.LANG_MISSING_DATA || langResult == TextToSpeech.LANG_NOT_SUPPORTED) {
                engine?.language = Locale.getDefault()
            }
            engine?.setSpeechRate(1.05f)
            ttsReady = true
            lastSpokenMs = System.currentTimeMillis()
            speakNow("Third eye ready")
        } else {
            runOnUiThread {
                connectionState = "TTS err $status"
                updateHud()
            }
        }
    }

    private fun speakNow(text: String) {
        val engine = tts ?: return
        if (!ttsReady) return
        engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "thirdeye_${System.currentTimeMillis()}")
    }

    private fun loadModelAndLabels() {
        try {
            labels = assets.open(LABELS_FILE).bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
            val afd = assets.openFd(MODEL_FILE)
            FileInputStream(afd.fileDescriptor).use { fis ->
                val channel = fis.channel
                val mapped = channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                val opts = Interpreter.Options().apply {
                    numThreads = 4
                }
                interpreter = Interpreter(mapped, opts)
            }
        } catch (e: Exception) {
            connectionState = "Model load error: ${e.message}"
            updateHud()
        }
    }

    override fun onResume() {
        super.onResume()
        checkAndStart()
        if (hasCameraPermission()) {
            startCamera()
        }
        if (hasLocationPermission()) {
            startLocationUpdates()
        }
    }

    override fun onPause() {
        super.onPause()
        stopLocationUpdates()
    }

    override fun onDestroy() {
        active = false
        stopLocationUpdates()
        stopScan()
        closeGatt()
        handler.removeCallbacksAndMessages(null)
        analysisExecutor.shutdown()
        audioExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
        interpreter?.close()
        super.onDestroy()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun hasLocationPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED

    private fun hasBlePermissions(): Boolean {
        val list = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= 31) {
            list += Manifest.permission.BLUETOOTH_SCAN
            list += Manifest.permission.BLUETOOTH_CONNECT
        } else {
            list += Manifest.permission.ACCESS_FINE_LOCATION
        }
        return list.all { ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED }
    }

    @SuppressLint("MissingPermission")
    private fun startLocationUpdates() {
        if (gpsTracking || !hasLocationPermission()) return
        val lm = locationManager ?: return
        try {
            gpsTracking = true
            val providers = lm.getProviders(true)
            var lastKnown: Location? = null
            for (provider in providers) {
                val loc = lm.getLastKnownLocation(provider)
                if (loc != null && (lastKnown == null || loc.time > lastKnown.time)) {
                    lastKnown = loc
                }
                lm.requestLocationUpdates(provider, 2000L, 1f, locationListener)
            }
            if (lastKnown != null) {
                locationListener.onLocationChanged(lastKnown)
            } else {
                gpsText = "GPS: searching..."
                updateHud()
            }
        } catch (e: Exception) {
            gpsTracking = false
            gpsText = "GPS err: ${e.message}"
            updateHud()
        }
    }

    private fun stopLocationUpdates() {
        if (!gpsTracking) return
        gpsTracking = false
        try {
            locationManager?.removeUpdates(locationListener)
        } catch (_: Exception) {
        }
    }

    private fun checkAndStart() {
        if (!hasCameraPermission() || !hasLocationPermission() || !hasBlePermissions()) {
            connectionState = "Missing permissions.\nGrant Camera, Location & Bluetooth."
            updateHud()
            return
        }
        startCamera()
        startLocationUpdates()

        val adapter = btAdapter
        if (adapter == null || !adapter.isEnabled) {
            connectionState = "Bluetooth is OFF.\nTurn it on to connect."
            updateHud()
            return
        }
        if (!active) {
            active = true
            startScan()
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()
                val preview = Preview.Builder().build().also {
                    it.setSurfaceProvider(previewView.surfaceProvider)
                }
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analysis.setAnalyzer(analysisExecutor) { imageProxy ->
                    processCameraFrame(imageProxy)
                }

                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
            } catch (e: Exception) {
                connectionState = "Camera error: ${e.message}"
                updateHud()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processCameraFrame(imageProxy: ImageProxy) {
        try {
            val interp = interpreter ?: return
            val t0 = System.nanoTime()

            val rawBitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

            val rotation = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rotation != 0) {
                val m = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, m, true).also {
                    if (it != rawBitmap) rawBitmap.recycle()
                }
            } else {
                rawBitmap
            }

            val scaledBitmap = Bitmap.createScaledBitmap(uprightBitmap, IMG_SIZE, IMG_SIZE, true)
            if (scaledBitmap != uprightBitmap) uprightBitmap.recycle()

            fillNchwBuffer(scaledBitmap)
            scaledBitmap.recycle()

            val outputs = mapOf(0 to outputArray)
            interp.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputs)

            val detections = decodeYolov8Output(outputArray[0])
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000f

            latestDetections = detections
            inferMs = elapsedMs

            evaluateWarningsAndBeeps(detections)
            overlayView.updateDetections(detections)
            updateHud()
        } finally {
            imageProxy.close()
        }
    }

    private fun fillNchwBuffer(bitmap: Bitmap) {
        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        bitmap.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)

        val planeSize = IMG_SIZE * IMG_SIZE
        val rOffset = 0
        val gOffset = planeSize * 4
        val bOffset = planeSize * 8

        for (i in 0 until planeSize) {
            val px = pixels[i]
            val r = ((px shr 16) and 0xFF) / 255.0f
            val g = ((px shr 8) and 0xFF) / 255.0f
            val b = (px and 0xFF) / 255.0f
            inputBuffer.putFloat(rOffset + i * 4, r)
            inputBuffer.putFloat(gOffset + i * 4, g)
            inputBuffer.putFloat(bOffset + i * 4, b)
        }
        inputBuffer.rewind()
    }

    private fun decodeYolov8Output(out: Array<FloatArray>): List<Detection> {
        // LiteRT YOLOv8 output [84][3549]: cx, cy, w, h are already normalized 0..1
        val candidates = ArrayList<Detection>()
        for (i in 0 until NUM_BOXES) {
            var bestScore = 0f
            var bestClass = -1
            for (c in 0 until NUM_CLASSES) {
                val score = out[4 + c][i]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestScore < CONF_THRESHOLD || bestClass < 0) continue

            val cx = out[0][i]
            val cy = out[1][i]
            val w = out[2][i]
            val h = out[3][i]

            val x1 = max(0f, cx - w / 2f)
            val y1 = max(0f, cy - h / 2f)
            val x2 = min(1f, cx + w / 2f)
            val y2 = min(1f, cy + h / 2f)

            val areaFrac = max(0f, x2 - x1) * max(0f, y2 - y1)
            if (areaFrac < MIN_AREA_FRAC) continue

            val midX = (x1 + x2) / 2f
            val zone = when {
                midX < CENTER_MIN_X -> "left"
                midX > CENTER_MAX_X -> "right"
                else -> "center"
            }
            val label = labels.getOrElse(bestClass) { "object" }
            candidates.add(Detection(RectF(x1, y1, x2, y2), areaFrac, zone, label, bestScore))
        }

        candidates.sortByDescending { it.conf }
        val kept = ArrayList<Detection>()
        for (cand in candidates) {
            val overlaps = kept.any { iou(it.rectNorm, cand.rectNorm) > IOU_THRESHOLD }
            if (!overlaps) kept.add(cand)
        }
        kept.sortWith(compareBy<Detection> { it.zone != "center" }.thenByDescending { it.areaFrac })
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val interW = max(0f, right - left)
        val interH = max(0f, bottom - top)
        val inter = interW * interH
        if (inter <= 0f) return 0f
        val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
        val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    private fun evaluateWarningsAndBeeps(detections: List<Detection>) {
        val now = System.currentTimeMillis()
        val dist = distanceCm

        // Proximity beep schedule matching Python beepTick()
        if (dist != null && dist in 0f..BEEP_MAX_CM) {
            val t = ((dist - BEEP_MIN_CM) / (BEEP_MAX_CM - BEEP_MIN_CM)).coerceIn(0f, 1f)
            val interval = BEEP_FAST_MS + (t * (BEEP_SLOW_MS - BEEP_FAST_MS)).toLong()
            if (now - lastBeepMs >= interval) {
                lastBeepMs = now
                val freq = if (dist < URGENT_CM) 1320 else 880
                playTone(freq, 70)
            }
        }

        val centerDet = detections.firstOrNull { it.zone == "center" }
        val confirmedClose = dist != null && dist < CLOSE_DIST_CM
        val centerValid = centerDet != null && (confirmedClose || centerDet.areaFrac >= CENTER_ALONE_MIN_AREA)

        recentCenterHits.addLast(centerValid)
        while (recentCenterHits.size > CONFIRM_WINDOW) {
            recentCenterHits.removeFirst()
        }
        val hits = recentCenterHits.count { it }
        val activeDet = if (hits >= CONFIRM_HITS && centerDet != null) {
            centerDet
        } else {
            detections.firstOrNull { it.zone != "center" }
        }

        // Speak every 5 seconds
        if (now - lastSpokenMs >= SPEAK_INTERVAL_MS) {
            val phrase = if (activeDet != null) {
                val dirPhrase = when (activeDet.zone) {
                    "left" -> "${activeDet.label} on the left"
                    "right" -> "${activeDet.label} on the right"
                    else -> "${activeDet.label} ahead"
                }
                if (dist != null && dist < URGENT_CM) "$dirPhrase, close" else dirPhrase
            } else {
                "Path clear"
            }
            lastSpokenMs = now
            speakNow(phrase)
        }
    }

    private fun playTone(freqHz: Int, durationMs: Int) {
        audioExecutor.execute {
            try {
                val sampleRate = 22050
                val numSamples = (sampleRate * durationMs) / 1000
                val samples = ShortArray(numSamples)
                for (i in 0 until numSamples) {
                    val angle = 2.0 * PI * i * freqHz / sampleRate
                    val env = 1.0 - (i.toDouble() / numSamples)
                    samples[i] = (sin(angle) * Short.MAX_VALUE * 0.25 * env).toInt().toShort()
                }
                val track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_ASSISTANCE_NAVIGATION_GUIDANCE)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(sampleRate)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(samples.size * 2)
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build()
                track.write(samples, 0, samples.size)
                track.play()
                Thread.sleep((durationMs + 25).toLong())
                track.stop()
                track.release()
            } catch (_: Exception) {
            }
        }
    }

    private fun updateHud() {
        runOnUiThread {
            val topObj = latestDetections.firstOrNull()
            val detSummary = if (topObj != null) {
                "${topObj.label} (${topObj.zone}, ${(topObj.conf * 100).toInt()}%)"
            } else {
                "none"
            }
            hudText.text = buildString {
                append("BLE: $connectionState | Dist: $distanceText | $modeText")
                append("\nYOLO (${inferMs.toInt()} ms): $detSummary")
                append("\n$gpsText")
            }
        }
    }

    // ================= BLE =================
    @SuppressLint("MissingPermission")
    private fun startScan() {
        if (!active || scanning || connected) return
        val scanner = btAdapter?.bluetoothLeScanner ?: return

        connectionState = "Scanning..."
        updateHud()

        val filter = ScanFilter.Builder()
            .setServiceUuid(ParcelUuid(SERVICE_UUID))
            .build()
        val settings = ScanSettings.Builder()
            .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
            .build()

        scanning = true
        scanner.startScan(listOf(filter), settings, scanCallback)
    }

    @SuppressLint("MissingPermission")
    private fun stopScan() {
        if (!scanning) return
        scanning = false
        try {
            btAdapter?.bluetoothLeScanner?.stopScan(scanCallback)
        } catch (_: Exception) {
        }
    }

    private val scanCallback = object : ScanCallback() {
        @SuppressLint("MissingPermission")
        override fun onScanResult(callbackType: Int, result: ScanResult) {
            if (!scanning) return
            stopScan()
            connectionState = "Connecting..."
            updateHud()
            gatt = result.device.connectGatt(this@MainActivity, false, gattCallback, BluetoothDevice.TRANSPORT_LE)
        }

        override fun onScanFailed(errorCode: Int) {
            scanning = false
            connectionState = "Scan err $errorCode"
            updateHud()
            scheduleReconnect()
        }
    }

    private val gattCallback = object : BluetoothGattCallback() {
        @SuppressLint("MissingPermission")
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            if (newState == BluetoothProfile.STATE_CONNECTED && status == BluetoothGatt.GATT_SUCCESS) {
                connected = true
                connectionState = "Discovering..."
                updateHud()
                g.discoverServices()
            } else {
                connected = false
                distanceCm = null
                distanceText = "-- cm"
                connectionState = "Reconnecting..."
                updateHud()
                closeGatt()
                scheduleReconnect()
            }
        }

        @SuppressLint("MissingPermission")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            val service = g.getService(SERVICE_UUID)
            val distChar = service?.getCharacteristic(DIST_UUID)
            if (distChar == null) {
                connectionState = "Service missing"
                updateHud()
                closeGatt()
                scheduleReconnect()
                return
            }
            connectionState = "Connected"
            updateHud()
            enableNotifications(g, distChar)
        }

        @SuppressLint("MissingPermission")
        override fun onDescriptorWrite(g: BluetoothGatt, descriptor: BluetoothGattDescriptor, status: Int) {
            if (descriptor.characteristic.uuid == DIST_UUID) {
                val buttonChar = g.getService(SERVICE_UUID)?.getCharacteristic(BUTTON_UUID)
                if (buttonChar != null) {
                    enableNotifications(g, buttonChar)
                }
            }
        }

        @Deprecated("Deprecated in Java")
        override fun onCharacteristicChanged(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic) {
            handleCharacteristic(characteristic.uuid, characteristic.value ?: return)
        }

        override fun onCharacteristicChanged(
            g: BluetoothGatt,
            characteristic: BluetoothGattCharacteristic,
            value: ByteArray
        ) {
            handleCharacteristic(characteristic.uuid, value)
        }
    }

    @SuppressLint("MissingPermission")
    private fun enableNotifications(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic) {
        g.setCharacteristicNotification(characteristic, true)
        val descriptor = characteristic.getDescriptor(CCCD_UUID) ?: return
        if (Build.VERSION.SDK_INT >= 33) {
            g.writeDescriptor(descriptor, BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE)
        } else {
            @Suppress("DEPRECATION")
            descriptor.value = BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
            @Suppress("DEPRECATION")
            g.writeDescriptor(descriptor)
        }
    }

    private fun handleCharacteristic(uuid: UUID, bytes: ByteArray) {
        when (uuid) {
            DIST_UUID -> {
                if (bytes.size >= 3) {
                    val raw = (bytes[0].toInt() and 0xFF) or ((bytes[1].toInt() and 0xFF) shl 8)
                    val sensorOk = (bytes[2].toInt() and 0xFF) == 1
                    if (!sensorOk || raw == 0xFFFF) {
                        distanceCm = null
                        distanceText = "No reading"
                    } else {
                        val cm = raw / 10.0f
                        distanceCm = cm
                        distanceText = String.format("%.1f cm", cm)
                    }
                    updateHud()
                }
            }
            BUTTON_UUID -> {
                if (bytes.isNotEmpty()) {
                    val mode = bytes[0].toInt() and 0xFF
                    modeText = "Mode $mode"
                    updateHud()
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun closeGatt() {
        try {
            gatt?.disconnect()
            gatt?.close()
        } catch (_: Exception) {
        }
        gatt = null
    }

    private fun scheduleReconnect() {
        if (!active) return
        handler.removeCallbacksAndMessages(null)
        handler.postDelayed({ startScan() }, 2000L)
    }
}

class DetectionOverlayView(context: Context) : View(context) {
    private var detections: List<Detection> = emptyList()

    private val boxPaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 5f
    }
    private val textBgPaint = Paint().apply {
        color = 0xCC000000.toInt()
        style = Paint.Style.FILL
    }
    private val textPaint = Paint().apply {
        color = Color.WHITE
        textSize = 36f
        isAntiAlias = true
    }

    fun updateDetections(newDetections: List<Detection>) {
        detections = newDetections
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        for (det in detections) {
            val left = det.rectNorm.left * w
            val top = det.rectNorm.top * h
            val right = det.rectNorm.right * w
            val bottom = det.rectNorm.bottom * h

            boxPaint.color = if (det.zone == "center") Color.RED else Color.GREEN
            canvas.drawRect(left, top, right, bottom, boxPaint)

            val caption = "${det.label} ${(det.conf * 100).toInt()}% [${det.zone}]"
            val textW = textPaint.measureText(caption)
            val labelTop = max(0f, top - 46f)
            canvas.drawRect(left, labelTop, min(w, left + textW + 16f), labelTop + 42f, textBgPaint)
            canvas.drawText(caption, left + 8f, labelTop + 32f, textPaint)
        }
    }
}