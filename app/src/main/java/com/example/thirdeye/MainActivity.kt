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
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.location.Geocoder
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import android.os.SystemClock
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Size
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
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
import org.json.JSONArray
import org.json.JSONObject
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
import kotlin.math.roundToInt
import kotlin.math.sin

data class Detection(
    val rectNorm: RectF,
    val midX: Float,
    val areaFrac: Float,
    val zone: String,     // "left", "center", "right"
    val label: String,
    val conf: Float
)

data class SavedSpot(
    val name: String,
    val lat: Double,
    val lon: Double
)

private fun norm(s: String): String {
    val sb = StringBuilder()
    for (ch in s.lowercase(Locale.ROOT)) {
        when (ch) {
            in '\u064B'..'\u065F', '\u0670', '\u0640' -> {}
            '\u0623', '\u0625', '\u0622', '\u0671' -> sb.append('\u0627')
            '\u0649' -> sb.append('\u064A')
            '\u0629' -> sb.append('\u0647')
            '\u0624' -> sb.append('\u0648')
            '\u0626' -> sb.append('\u064A')
            in '\u0660'..'\u0669' -> sb.append(('0'.code + (ch.code - 0x0660)).toChar())
            in '\u06F0'..'\u06F9' -> sb.append(('0'.code + (ch.code - 0x06F0)).toChar())
            else -> sb.append(ch)
        }
    }
    return sb.toString().replace(Regex("\\s+"), " ").trim()
}

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        val SERVICE_UUID: UUID = UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
        val DIST_UUID: UUID    = UUID.fromString("6e400002-b5a3-f393-e0a9-e50e24dcca9e")
        val BUTTON_UUID: UUID  = UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e")
        val CCCD_UUID: UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

        private const val USE_HEAVY_YOLO26X = false
        private val MODEL_CANDIDATES = if (USE_HEAVY_YOLO26X) {
            listOf("yolo26x.tflite", "yolo26m.tflite", "yolov8m.tflite", "yolov8s.tflite", "yolov8n.tflite")
        } else {
            listOf("yolo26s.tflite", "yolov8s.tflite", "yolov8n.tflite")
        }
        private const val DEPTH_MODEL_ASSET = "depth_anything_v2_small_wi8_afp32.tflite"
        private const val DEPTH_INTERVAL_MS = 600L

        private const val LABELS_FILE = "labels.txt"
        private const val IMG_SIZE = 416
        private const val NUM_CLASSES = 80
        private const val NUM_BOXES = 3549

        private const val PREFS_NAME = "thirdeye_prefs"
        private const val KEY_SPOTS = "saved_spots_json"
        private const val KEY_LANG = "speech_lang"

        private const val CONF_THRESHOLD = 0.45f
        private const val IOU_THRESHOLD = 0.45f
        private const val MIN_AREA_FRAC = 0.025f
        private const val CENTER_MIN_X = 0.28f
        private const val CENTER_MAX_X = 0.72f
        private const val CENTER_ALONE_MIN_AREA = 0.09f

        private const val WALL_DIST_CM = 45.0f
        private const val CLOSE_DIST_CM = 150.0f
        private const val URGENT_CM = 80.0f

        private const val SPEAK_INTERVAL_MS = 2000L
        private const val CHANGE_MIN_GAP_MS = 2000L
        private const val RETURN_TO_BASE_MS = 6000L
        private const val CONFIRM_WINDOW = 4
        private const val CONFIRM_HITS = 2

        private const val BEEP_MAX_CM = 150.0f
        private const val BEEP_MIN_CM = 30.0f
        private const val BEEP_SLOW_MS = 700L
        private const val BEEP_FAST_MS = 160L

        private val VOICE_LOCALES = listOf("en-US", "ar-EG")
    }

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var hudText: TextView
    private lateinit var langButton: Button
    private val modeButtons = mutableListOf<Button>()

    private val handler = Handler(Looper.getMainLooper())
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val depthExecutor = Executors.newSingleThreadExecutor()
    private val audioExecutor = Executors.newSingleThreadExecutor()
    private val geoExecutor = Executors.newSingleThreadExecutor()

    private var btAdapter: BluetoothAdapter? = null
    private var gatt: BluetoothGatt? = null
    private var scanning = false
    @Volatile private var connected = false
    private var active = false

    private var connectionState = "Waiting for permissions..."
    @Volatile private var distanceCm: Float? = null
    private var distanceText = "-- cm"
    @Volatile private var currentMode = 1
    private var baseMode = 1
    private var modeText = "M1:Walk"
    private var navTargetLabel: String? = null

    @Volatile private var speechLang = "en"

    private var locationManager: LocationManager? = null
    private var gpsTracking = false
    private var currentLocation: Location? = null
    private var gpsText = "GPS: waiting..."
    private var addressSummary: String? = null
    private val savedSpots = mutableListOf<SavedSpot>()

    private var interpreter: Interpreter? = null
    private var modelName = "none"
    private var lastModelError: String? = null
    private var heavyInterpreter: Interpreter? = null
    private var heavyModelName: String = "none"
    @Volatile private var pendingHeavyRoiCheck: Boolean = false
    private val heavyLock = Any()

    // Async depth estimation state (separate from YOLO hot path)
    private var depthEstimator: DepthEstimator? = null
    @Volatile private var depthBusy = false
    @Volatile private var lastDepthRunMs = 0L
    @Volatile private var latestClearLane = ClearLane.CENTER
    @Volatile private var depthInferMs: Long = 0L

    private var lastSpokenText: String = ""
    private var lastSpokenAtMs: Long = 0L
    private val ttsCooldownMs: Long = 2600L
    private var labels: List<String> = emptyList()
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 3 * IMG_SIZE * IMG_SIZE).order(ByteOrder.nativeOrder())
    private val outputArray = Array(1) { Array(4 + NUM_CLASSES) { FloatArray(NUM_BOXES) } }
    @Volatile private var latestDetections: List<Detection> = emptyList()
    private var inferMs: Float = 0f

    private var tts: TextToSpeech? = null
    private var ttsReady = false
    @Volatile private var isSpeaking = false
    private var speechRecognizer: SpeechRecognizer? = null
    private var listeningForVoice = false
    private var voiceLocaleIdx = 0
    private var voiceStatusText = "Voice: idle"
    private var clientErrorStreak = 0
    private val recentCenterHits = ArrayDeque<Boolean>()
    private var lastSpokenMs: Long = 0L
    private var lastPhrase: String = ""
    private var lastBeepMs: Long = 0L

    private val kwLangArabic = listOf("arabic", "عربي", "العربية", "تكلم عربي").map { norm(it) }
    private val kwLangEnglish = listOf("english", "انجليزي", "الانجليزية", "اتكلم انجليزي").map { norm(it) }
    private val kwWalk = listOf("walk mode", "walk", "mode 1", "mode one", "وضع المشي", "المشي", "وضع 1").map { norm(it) }
    private val kwLocate = listOf("locate mode", "locate", "mode 2", "mode two", "وضع 2", "تحديد الموقع").map { norm(it) }
    private val kwSave = listOf("save spot", "save location", "mark spot", "mode 3", "mode three", "احفظ المكان", "وضع 3").map { norm(it) }
    private val kwBeeps = listOf("beeps only", "beep mode", "quiet mode", "mute", "mode 4", "mode four", "صافرات", "وضع 4").map { norm(it) }
    private val kwNavMode = listOf("nav mode", "navigation mode", "directions mode", "mode 5", "mode five", "وضع الملاحة", "وضع 5").map { norm(it) }
    private val kwWhere = listOf("where am i", "my location", "gps", "coordinates", "انا فين", "موقعي", "مكاني").map { norm(it) }
    private val kwLastSpot = listOf("last spot", "saved spot", "my spot", "اخر مكان", "المكان المحفوظ").map { norm(it) }
    private val navPrefixes = listOf(
        "navigate to", "take me to", "directions to", "route to", "go to",
        "وديني الى", "وديني", "خدني الى", "خدني", "وصلني الى", "وصلني",
        "اذهب الى", "اتجه الى", "روح الى", "روح", "ملاحة الى"
    ).map { norm(it) + " " }.sortedByDescending { it.length }

    private val reconnectRunnable = Runnable { startScan() }
    private val beepTickerRunnable = object : Runnable {
        override fun run() {
            if (active) {
                tickProximityBeeps()
                handler.postDelayed(this, 100L)
            }
        }
    }
    private val restartVoiceRunnable = Runnable {
        if (active && !isSpeaking && hasAudioPermission()) {
            startVoiceCommandListening()
        }
    }
    private val returnToBaseRunnable = Runnable {
        if (currentMode == 2 || currentMode == 3) {
            currentMode = baseMode
            modeText = modeLabel(currentMode)
            lastPhrase = ""
            refreshControls()
            updateHud()
        }
    }

    private val locationListener = object : LocationListener {
        override fun onLocationChanged(location: Location) {
            val prev = currentLocation
            if (location.provider == LocationManager.NETWORK_PROVIDER && prev != null &&
                prev.provider == LocationManager.GPS_PROVIDER && location.time - prev.time < 15000L
            ) return
            currentLocation = location
            gpsText = String.format(Locale.US, "GPS: %.5f, %.5f (±%.0fm)", location.latitude, location.longitude, location.accuracy)
            updateHud()
            reverseGeocodeAsync(location)
        }
        @Deprecated("Deprecated in Android") override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {}
        override fun onProviderEnabled(provider: String) {}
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
                Manifest.permission.RECORD_AUDIO,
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
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { checkAndStart() }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()
    private fun t(en: String, ar: String): String = if (speechLang == "ar") ar else en
    private fun modeLabel(mode: Int): String = when (mode) {
        1 -> "M1:Walk"
        2 -> "M2:Locate"
        3 -> "M3:SaveSpot"
        4 -> "M4:BeepsOnly"
        else -> "M5:Nav"
    }

    private fun buildControls(): LinearLayout {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xDD111111.toInt())
            setPadding(dp(6), dp(6), dp(6), dp(6))
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.BOTTOM)
        }
        val scroll = HorizontalScrollView(this).apply { isFillViewport = true }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val defs = listOf(
            Triple(1, "M1\nWalk", "Mode 1, walk"),
            Triple(2, "M2\nLocate", "Mode 2, locate"),
            Triple(3, "M3\nSave", "Mode 3, save spot"),
            Triple(4, "M4\nBeeps", "Mode 4, beeps only"),
            Triple(5, "M5\nNav", "Mode 5, directions")
        )
        for ((mode, label, desc) in defs) {
            val b = Button(this).apply {
                text = label
                isAllCaps = false
                textSize = 13f
                setTextColor(Color.WHITE)
                contentDescription = desc
                layoutParams = LinearLayout.LayoutParams(dp(82), dp(78)).apply { setMargins(dp(3), dp(3), dp(3), dp(3)) }
                setOnClickListener { applyButtonMode(mode) }
            }
            modeButtons.add(b)
            row.addView(b)
        }
        scroll.addView(row)
        langButton = Button(this).apply {
            isAllCaps = false
            textSize = 14f
            setTextColor(Color.WHITE)
            setBackgroundColor(0xFF1565C0.toInt())
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(50)).apply { setMargins(dp(3), dp(4), dp(3), dp(3)) }
            setOnClickListener { setSpeechLanguage(if (speechLang == "ar") "en" else "ar") }
        }
        bar.addView(scroll)
        bar.addView(langButton)
        return bar
    }

    private fun refreshControls() {
        runOnUiThread {
            modeButtons.forEachIndexed { i, b ->
                b.setBackgroundColor(if (currentMode == i + 1) 0xFF2E7D32.toInt() else 0xFF424242.toInt())
            }
            if (::langButton.isInitialized) {
                langButton.text = if (speechLang == "ar") "اللغة: العربية  |  tap for English" else "Language: English  |  اضغط للعربية"
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        speechLang = getSharedPreferences(PREFS_NAME, MODE_PRIVATE).getString(KEY_LANG, "en") ?: "en"
        loadSavedSpots()

        val root = FrameLayout(this)
        previewView = PreviewView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
        overlayView = DetectionOverlayView(this).apply {
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT)
        }
        hudText = TextView(this).apply {
            textSize = 13f
            setTextColor(Color.WHITE)
            setBackgroundColor(0xBB111111.toInt())
            setPadding(24, 18, 24, 18)
            gravity = Gravity.START
            layoutParams = FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT, Gravity.TOP)
        }

        root.addView(previewView)
        root.addView(overlayView)
        root.addView(hudText)
        root.addView(buildControls())
        setContentView(root)
        refreshControls()

        tts = TextToSpeech(this, this)
        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        loadModelAndLabels()
        loadDepthEstimator()
        btAdapter = (getSystemService(BLUETOOTH_SERVICE) as BluetoothManager).adapter
        permissionLauncher.launch(neededPermissions)
    }

    private fun loadDepthEstimator() {
        try {
            depthEstimator = DepthEstimator(this, DEPTH_MODEL_ASSET)
            android.util.Log.i("ThirdEye", "Loaded depth model: $DEPTH_MODEL_ASSET")
        } catch (t: Throwable) {
            depthEstimator = null
            android.util.Log.e("ThirdEye", "Failed loading depth model $DEPTH_MODEL_ASSET", t)
        }
    }

    // ... [Keep applyTtsLanguage, onInit, setSpeechLanguage, speakNow, SpeechRecognizer, etc. unchanged] ...

    override fun onDestroy() {
        active = false
        handler.removeCallbacks(beepTickerRunnable)
        handler.removeCallbacksAndMessages(null)
        stopLocationUpdates()
        stopVoiceCommandListening()
        recreateSpeechRecognizer()
        stopScan()
        closeGatt()
        analysisExecutor.shutdown()
        depthExecutor.shutdown()
        audioExecutor.shutdown()
        geoExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
        interpreter?.close()
        heavyInterpreter?.close()
        depthEstimator?.close()
        super.onDestroy()
    }

    // ... [Keep permission & camera setup helpers unchanged] ...

    private fun processCameraFrame(imageProxy: ImageProxy) {
        try {
            val interp = interpreter ?: return
            val t0 = System.nanoTime()
            val rawBitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
            val rotation = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rotation != 0) {
                Bitmap.createBitmap(rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height, Matrix().apply { postRotate(rotation.toFloat()) }, true).also {
                    if (it != rawBitmap) rawBitmap.recycle()
                }
            } else rawBitmap

            // Offload Depth Anything V2 Small on a separate throttled executor
            val depthRef = depthEstimator
            val nowMs = SystemClock.elapsedRealtime()
            if (depthRef != null && !depthBusy && (nowMs - lastDepthRunMs) >= DEPTH_INTERVAL_MS) {
                depthBusy = true
                lastDepthRunMs = nowMs
                val depthCopy = uprightBitmap.copy(Bitmap.Config.ARGB_8888, false)
                depthExecutor.execute {
                    val dStart = SystemClock.elapsedRealtime()
                    try {
                        latestClearLane = depthRef.findClearLane(depthCopy)
                        depthInferMs = SystemClock.elapsedRealtime() - dStart
                    } catch (t: Throwable) {
                        android.util.Log.e("ThirdEye", "Depth inference failed", t)
                    } finally {
                        depthCopy.recycle()
                        depthBusy = false
                    }
                }
            }

            val scaledBitmap = Bitmap.createScaledBitmap(uprightBitmap, IMG_SIZE, IMG_SIZE, true)
            if (scaledBitmap != uprightBitmap) uprightBitmap.recycle()
            fillNchwBuffer(scaledBitmap)
            scaledBitmap.recycle()
            val detections = runYoloInference(interp)
            latestDetections = detections
            inferMs = (System.nanoTime() - t0) / 1_000_000f
            evaluateWarningsAndBeeps(detections)
            overlayView.updateDetections(detections)
            updateHud()
        } finally {
            imageProxy.close()
        }
    }

    // ... [Keep runYoloInference, decodeEndToEndOutput, fillNchwBuffer, decodeYolov8Output, iou, heavy ROI methods unchanged] ...

    private fun evaluateWarningsAndBeeps(detections: List<Detection>) {
        val now = System.currentTimeMillis()
        val dist = distanceCm
        val isVeryCloseSurface = dist != null && dist in 0f..WALL_DIST_CM

        val centerDet = detections.firstOrNull { it.zone == "center" }
        val confirmedClose = dist != null && dist < CLOSE_DIST_CM
        val centerValid = centerDet != null && (confirmedClose || centerDet.areaFrac >= CENTER_ALONE_MIN_AREA)

        recentCenterHits.addLast(centerValid || isVeryCloseSurface)
        while (recentCenterHits.size > CONFIRM_WINDOW) recentCenterHits.removeFirst()
        val hits = recentCenterHits.count { it }

        val activeDet = when {
            centerDet != null && (hits >= CONFIRM_HITS || centerDet.conf >= 0.65f) -> centerDet
            isVeryCloseSurface && centerDet == null -> Detection(RectF(0.25f, 0.25f, 0.75f, 0.75f), 0.5f, 0.25f, "center", "wall", 1.0f)
            else -> detections.firstOrNull { it.zone != "center" }
        }

        val panX = activeDet?.midX ?: 0.5f
        if (dist != null && dist in 0f..BEEP_MAX_CM) {
            val tt = ((dist - BEEP_MIN_CM) / (BEEP_MAX_CM - BEEP_MIN_CM)).coerceIn(0f, 1f)
            val interval = BEEP_FAST_MS + (tt * (BEEP_SLOW_MS - BEEP_FAST_MS)).toLong()
            if (now - lastBeepMs >= interval) {
                lastBeepMs = now
                playSpatialTone(if (dist < URGENT_CM) 1320 else 880, 70, panX)
            }
        }

        if (currentMode == 1 || currentMode == 5) {
            val uncertain = activeDet == null && hits > 0
            if (!uncertain && !isSpeaking) {
                val lane = latestClearLane
                val phrase = if (activeDet != null) {
                    val objName = if (activeDet.label == "wall") t("wall", "جدار") else activeDet.label
                    val posPhrase = when (activeDet.zone) {
                        "left" -> t("$objName on the left", "$objName على يسارك")
                        "right" -> t("$objName on the right", "$objName على يمينك")
                        else -> t("$objName ahead", "$objName أمامك")
                    }
                    val distPhrase = if (dist != null && dist > 0f) {
                        val cm = dist.roundToInt()
                        if (speechLang == "ar") "، المسافة $cm سم" else ", $cm cm"
                    } else ""
                    val avoidPhrase = when (activeDet.zone) {
                        "left" -> t(", turn right", "، اتجه يميناً")
                        "right" -> t(", turn left", "، اتجه يساراً")
                        else -> when (lane) {
                            ClearLane.RIGHT -> t(", turn right", "، اتجه يميناً")
                            ClearLane.LEFT -> t(", turn left", "، اتجه يساراً")
                            ClearLane.BLOCKED -> t(", stop and turn around", "، توقف واستدر")
                            ClearLane.CENTER -> {
                                val hasLeft = detections.any { it.zone == "left" }
                                val hasRight = detections.any { it.zone == "right" }
                                when {
                                    !hasRight -> t(", turn right", "، اتجه يميناً")
                                    !hasLeft -> t(", turn left", "، اتجه يساراً")
                                    else -> t(", stop and turn around", "، توقف واستدر")
                                }
                            }
                        }
                    }
                    "$posPhrase$distPhrase$avoidPhrase"
                } else if (!connected && lane == ClearLane.BLOCKED) {
                    t("Obstacle ahead, stop", "عائق أمامك، توقف")
                } else if (!connected) {
                    t("Distance sensor not connected", "حساس المسافة غير متصل")
                } else {
                    t("Path clear", "الطريق خالي")
                }

                val sinceMs = now - lastSpokenMs
                if ((phrase != lastPhrase && sinceMs >= CHANGE_MIN_GAP_MS) || sinceMs >= SPEAK_INTERVAL_MS) {
                    lastSpokenMs = now
                    lastPhrase = phrase
                    speakNow(phrase)
                }
            }
        }
    }

    // ... [Keep playSpatialTone and applyButtonMode unchanged] ...

    private fun updateHud() {
        runOnUiThread {
            val topObj = latestDetections.firstOrNull()
            val detSummary = topObj?.let { "${it.label} (${it.zone}, ${(it.conf * 100).toInt()}%)" } ?: "none"
            val spotSummary = savedSpots.lastOrNull()?.let { " | Saved: ${it.name}" } ?: ""
            hudText.text = buildString {
                append("BLE: $connectionState | Dist: $distanceText | Lane: $latestClearLane (${depthInferMs}ms) | $modeText$spotSummary")
                append("\nYOLO $modelName (${inferMs.toInt()} ms): $detSummary | $voiceStatusText")
                if (interpreter == null && lastModelError != null) append("\nErr: $lastModelError")
                append("\n$gpsText")
                if (addressSummary != null) append(" — $addressSummary")
            }
        }
    }

    // ... [Keep BLE scan/connect callbacks unchanged] ...
}