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
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.Context
import android.content.Intent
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

        private val MODEL_CANDIDATES = listOf("yolov8n.tflite", "yolov8s.tflite")
        private const val LABELS_FILE = "labels.txt"
        private const val IMG_SIZE = 416
        private const val NUM_CLASSES = 80
        private const val NUM_BOXES = 3549

        private const val PREFS_NAME = "thirdeye_prefs"
        private const val KEY_SPOTS = "saved_spots_json"
        private const val KEY_LANG = "speech_lang"

        // Detection & warning settings
        private const val CONF_THRESHOLD = 0.40f
        private const val IOU_THRESHOLD = 0.45f
        private const val MIN_AREA_FRAC = 0.02f
        private const val CENTER_MIN_X = 0.28f
        private const val CENTER_MAX_X = 0.72f
        private const val CENTER_ALONE_MIN_AREA = 0.10f

        private const val WALL_DIST_CM = 45.0f
        private const val CLOSE_DIST_CM = 150.0f
        private const val URGENT_CM = 80.0f

        // 2-second delay between spoken model outputs to prevent overwhelming the user
        private const val SPEAK_INTERVAL_MS = 2000L
        private const val CHANGE_MIN_GAP_MS = 2000L
        private const val RETURN_TO_BASE_MS = 6000L
        private const val CONFIRM_WINDOW = 4
        private const val CONFIRM_HITS = 3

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
    private val audioExecutor = Executors.newSingleThreadExecutor()
    private val geoExecutor = Executors.newSingleThreadExecutor()

    // BLE state
    private var btAdapter: BluetoothAdapter? = null
    private var gatt: BluetoothGatt? = null
    private var scanning = false
    @Volatile private var connected = false
    private var active = false

    private var connectionState = "Waiting for permissions..."
    @Volatile private var distanceCm: Float? = null
    private var distanceText = "-- cm"
    @Volatile private var currentMode = 1 // 1:Walk, 2:Locate, 3:SaveSpot, 4:BeepsOnly, 5:Nav
    private var baseMode = 1
    private var modeText = "M1:Walk"
    private var navTargetLabel: String? = null

    @Volatile private var speechLang = "en"

    // GPS & Saved Spots state
    private var locationManager: LocationManager? = null
    private var gpsTracking = false
    private var currentLocation: Location? = null
    private var gpsText = "GPS: waiting..."
    private var addressSummary: String? = null
    private val savedSpots = mutableListOf<SavedSpot>()

    // YOLO / TFLite state
    private var interpreter: Interpreter? = null
    private var modelName = "none"
    private var labels: List<String> = emptyList()
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4 * 3 * IMG_SIZE * IMG_SIZE).order(ByteOrder.nativeOrder())
    private val outputArray = Array(1) { Array(4 + NUM_CLASSES) { FloatArray(NUM_BOXES) } }
    private var latestDetections: List<Detection> = emptyList()
    private var inferMs: Float = 0f

    // TTS & Voice Command state
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    @Volatile private var isSpeaking = false
    private var speechRecognizer: SpeechRecognizer? = null
    private var listeningForVoice = false
    private var voiceLocaleIdx = 0
    private var voiceStatusText = "Voice: idle"
    private val recentCenterHits = ArrayDeque<Boolean>()
    private var lastSpokenMs: Long = 0L
    private var lastPhrase: String = ""
    private var lastBeepMs: Long = 0L

    private val kwLangArabic = listOf("arabic", "عربي", "العربية", "تكلم عربي").map { norm(it) }
    private val kwLangEnglish = listOf("english", "انجليزي", "الانجليزية", "اتكلم انجليزي").map { norm(it) }
    private val kwWalk = listOf(
        "walk mode", "walk", "mode 1", "mode one",
        "وضع المشي", "المشي", "مشي", "وضع 1", "وضع واحد", "الوضع الاول"
    ).map { norm(it) }
    private val kwLocate = listOf(
        "locate mode", "locate", "mode 2", "mode two", "mode to",
        "وضع 2", "وضع اتنين", "الوضع الثاني", "تحديد الموقع", "حدد الموقع"
    ).map { norm(it) }
    private val kwSave = listOf(
        "save spot", "save location", "mark spot", "mode 3", "mode three",
        "احفظ المكان", "احفظ الموقع", "وضع 3", "وضع ثلاثة", "الوضع الثالث"
    ).map { norm(it) }
    private val kwBeeps = listOf(
        "beeps only", "beep mode", "quiet mode", "mute", "mode 4", "mode four",
        "صافرات", "صفارات", "تنبيهات فقط", "الوضع الصامت", "كتم", "وضع 4"
    ).map { norm(it) }
    private val kwNavMode = listOf(
        "nav mode", "navigation mode", "directions mode", "mode 5", "mode five",
        "وضع الملاحة", "وضع الاتجاهات", "وضع 5", "وضع خمسة"
    ).map { norm(it) }
    private val kwWhere = listOf(
        "where am i", "my location", "gps", "coordinates",
        "انا فين", "فين انا", "موقعي", "مكاني", "احداثيات", "جي بي اس"
    ).map { norm(it) }
    private val kwLastSpot = listOf(
        "last spot", "saved spot", "my spot",
        "اخر مكان", "المكان المحفوظ", "المكان الاخير"
    ).map { norm(it) }
    private val navPrefixes = listOf(
        "navigate to", "take me to", "directions to", "route to", "go to",
        "وديني الى", "وديني", "خدني الى", "خدني", "وصلني الى", "وصلني",
        "اذهب الى", "اتجه الى", "روح الى", "روح", "ملاحة الى"
    ).map { norm(it) + " " }.sortedByDescending { it.length }

    private val reconnectRunnable = Runnable { startScan() }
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
            gpsText = String.format(
                Locale.US,
                "GPS: %.5f, %.5f (±%.0fm)",
                location.latitude,
                location.longitude,
                location.accuracy
            )
            updateHud()
            reverseGeocodeAsync(location)
        }

        @Deprecated("Deprecated in Android")
        override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {}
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
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            checkAndStart()
        }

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
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM
            )
        }
        val scroll = HorizontalScrollView(this).apply {
            isFillViewport = true
        }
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
                layoutParams = LinearLayout.LayoutParams(dp(82), dp(78)).apply {
                    setMargins(dp(3), dp(3), dp(3), dp(3))
                }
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
            contentDescription = "Change voice language"
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(50)
            ).apply { setMargins(dp(3), dp(4), dp(3), dp(3)) }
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
                langButton.text = if (speechLang == "ar") {
                    "اللغة: العربية  |  tap for English"
                } else {
                    "Language: English  |  اضغط للعربية"
                }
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
            textSize = 13f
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
        root.addView(buildControls())
        setContentView(root)
        refreshControls()

        tts = TextToSpeech(this, this)
        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        loadModelAndLabels()

        val manager = getSystemService(BLUETOOTH_SERVICE) as BluetoothManager
        btAdapter = manager.adapter
        permissionLauncher.launch(neededPermissions)
    }

    // ================= TTS =================
    private fun applyTtsLanguage(): Boolean {
        val engine = tts ?: return false
        val locale = if (speechLang == "ar") Locale.forLanguageTag("ar") else Locale.US
        val r = engine.setLanguage(locale)
        return r != TextToSpeech.LANG_MISSING_DATA && r != TextToSpeech.LANG_NOT_SUPPORTED
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val engine = tts
            if (!applyTtsLanguage()) {
                speechLang = "en"
                applyTtsLanguage()
            }
            engine?.setSpeechRate(1.05f)
            engine?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    isSpeaking = true
                }

                override fun onDone(utteranceId: String?) {
                    isSpeaking = false
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 400L)
                }

                @Deprecated("Deprecated in Android")
                override fun onError(utteranceId: String?) {
                    isSpeaking = false
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 500L)
                }
            })
            ttsReady = true
            lastSpokenMs = System.currentTimeMillis()
            refreshControls()
            speakNow(t("Third eye ready", "العين الثالثة جاهزة"), force = true)
        } else {
            runOnUiThread {
                connectionState = "TTS err $status"
                updateHud()
            }
        }
    }

    private fun setSpeechLanguage(lang: String) {
        val previous = speechLang
        speechLang = lang
        if (!applyTtsLanguage()) {
            speechLang = previous
            applyTtsLanguage()
            refreshControls()
            speakNow(
                t(
                    "That voice language is not installed on this phone.",
                    "لغة الصوت هذه غير مثبتة على الهاتف."
                ),
                force = true
            )
            return
        }
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putString(KEY_LANG, speechLang).apply()
        lastPhrase = ""
        refreshControls()
        speakNow(t("Switched to English", "تم التحويل إلى العربية"), force = true)
        addressSummary = null
        currentLocation?.let { reverseGeocodeAsync(it) }
    }

    private fun speakNow(text: String, force: Boolean = false) {
        if (!force && currentMode == 4) return
        val engine = tts ?: return
        if (!ttsReady) return
        handler.removeCallbacks(restartVoiceRunnable)
        stopVoiceCommandListening()
        isSpeaking = true
        engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "thirdeye_${System.currentTimeMillis()}")
    }

    // ================= SPEECH-TO-TEXT =================
    private fun voiceTag(): String = VOICE_LOCALES[voiceLocaleIdx].substringBefore('-').uppercase(Locale.ROOT)

    private fun flipVoiceLocale() {
        voiceLocaleIdx = (voiceLocaleIdx + 1) % VOICE_LOCALES.size
    }

    private fun recreateSpeechRecognizer() {
        try {
            speechRecognizer?.destroy()
        } catch (_: Exception) {
        }
        speechRecognizer = null
    }

    private fun setupSpeechRecognizerIfNeeded() {
        if (speechRecognizer != null) return
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            voiceStatusText = "Voice: not available"
            updateHud()
            return
        }
        speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this).apply {
            setRecognitionListener(object : RecognitionListener {
                override fun onReadyForSpeech(params: Bundle?) {
                    voiceStatusText = "Voice: listening (${voiceTag()})"
                    updateHud()
                }

                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {
                    listeningForVoice = false
                }

                override fun onError(error: Int) {
                    listeningForVoice = false
                    voiceStatusText = "Voice: retry ($error)"
                    if (error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY || error == SpeechRecognizer.ERROR_CLIENT) {
                        recreateSpeechRecognizer()
                    } else {
                        flipVoiceLocale()
                    }
                    updateHud()
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 1200L)
                }

                override fun onResults(results: Bundle?) {
                    listeningForVoice = false
                    voiceStatusText = "Voice: idle"
                    val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()
                    val matched = handleVoiceCommand(matches)
                    if (!matched) flipVoiceLocale()
                    updateHud()
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 900L)
                }

                override fun onPartialResults(partialResults: Bundle?) {}
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })
        }
    }

    @SuppressLint("MissingPermission")
    private fun startVoiceCommandListening() {
        if (!active || isSpeaking || listeningForVoice || !hasAudioPermission()) return
        runOnUiThread {
            try {
                setupSpeechRecognizerIfNeeded()
                val sr = speechRecognizer ?: return@runOnUiThread
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, VOICE_LOCALES[voiceLocaleIdx])
                    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
                    putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 5)
                }
                listeningForVoice = true
                voiceStatusText = "Voice: starting (${voiceTag()})..."
                updateHud()
                sr.startListening(intent)
            } catch (e: Exception) {
                listeningForVoice = false
                recreateSpeechRecognizer()
                voiceStatusText = "Voice err: ${e.message}"
                updateHud()
                handler.postDelayed(restartVoiceRunnable, 1500L)
            }
        }
    }

    private fun stopVoiceCommandListening() {
        listeningForVoice = false
        runOnUiThread {
            try {
                speechRecognizer?.cancel()
            } catch (_: Exception) {
            }
        }
    }

    private fun hit(text: String, keywords: List<String>): Boolean = keywords.any { it in text }

    private fun destinationFrom(raw: String): String? {
        val clean = norm(raw)
        for (p in navPrefixes) {
            if (clean.startsWith(p)) {
                val prefixWords = p.trim().split(" ").size
                val words = raw.trim().split(Regex("\\s+"))
                val dest = words.drop(prefixWords).joinToString(" ").trim()
                return dest.ifBlank { null }
            }
        }
        return null
    }

    private fun handleVoiceCommand(matches: List<String>): Boolean {
        if (matches.isEmpty()) return false

        for (m in matches) {
            val dest = destinationFrom(m)
            if (dest != null) {
                currentMode = 5
                modeText = modeLabel(5)
                navTargetLabel = dest
                refreshControls()
                updateHud()
                startNavigation(dest)
                return true
            }
        }

        val all = norm(matches.joinToString(" "))
        if (all.isBlank()) return false

        return when {
            hit(all, kwLangArabic) -> { setSpeechLanguage("ar"); true }
            hit(all, kwLangEnglish) -> { setSpeechLanguage("en"); true }
            hit(all, kwNavMode) -> { applyButtonMode(5); true }
            hit(all, kwSave) -> { applyButtonMode(3); true }
            hit(all, kwBeeps) -> { applyButtonMode(4); true }
            hit(all, kwWhere) -> { announceLocationAndNearestSpot(); true }
            hit(all, kwLocate) -> { applyButtonMode(2); true }
            hit(all, kwWalk) -> { applyButtonMode(1); true }
            else -> false
        }
    }

    // ================= NAVIGATION =================
    private fun findSpot(dest: String): SavedSpot? {
        val d = norm(dest)
        if (kwLastSpot.any { it in d }) return savedSpots.lastOrNull()
        val m = Regex("(?:spot|مكان)\\s*(\\d+)").find(d) ?: return null
        val n = m.groupValues[1].toIntOrNull() ?: return null
        return savedSpots.getOrNull(n - 1)
    }

    private fun startNavigation(destination: String) {
        val spot = findSpot(destination)
        val loc = currentLocation
        if (spot != null && loc != null) {
            val spotLoc = Location("spot").apply {
                latitude = spot.lat
                longitude = spot.lon
            }
            val meters = loc.distanceTo(spotLoc).roundToInt()
            val dir = bearingToCardinal(loc.bearingTo(spotLoc))
            speakNow(
                t(
                    "${spot.name} is $meters meters $dir. Opening walking directions.",
                    "${spot.name} على بعد $meters متر باتجاه $dir. جاري فتح الاتجاهات."
                ),
                force = true
            )
        } else {
            speakNow(
                t("Starting walking directions to $destination", "جاري بدء الاتجاهات إلى $destination"),
                force = true
            )
        }

        val target = if (spot != null) {
            String.format(Locale.US, "%.6f,%.6f", spot.lat, spot.lon)
        } else {
            Uri.encode(destination)
        }
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse("google.navigation:q=$target&mode=w"))
            .setPackage("com.google.android.apps.maps")
        handler.postDelayed({
            try {
                startActivity(intent)
            } catch (_: Exception) {
                speakNow(t("Google Maps is not available", "خرائط جوجل غير متاحة"), force = true)
            }
        }, 1800L)
    }

    // ================= MODEL =================
    private fun loadModelAndLabels() {
        try {
            labels = assets.open(LABELS_FILE).bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
        } catch (_: Exception) {
            labels = emptyList()
        }
        for (name in MODEL_CANDIDATES) {
            try {
                val afd = assets.openFd(name)
                FileInputStream(afd.fileDescriptor).use { fis ->
                    val channel = fis.channel
                    val mapped = channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                    val opts = Interpreter.Options().apply { numThreads = 4 }
                    interpreter = Interpreter(mapped, opts)
                }
                modelName = name
                return
            } catch (_: Exception) {
            }
        }
        connectionState = "Model load error: no model in assets"
        updateHud()
    }

    // ================= SAVED SPOTS & GEOCODING =================
    private fun loadSavedSpots() {
        savedSpots.clear()
        val raw = getSharedPreferences(PREFS_NAME, MODE_PRIVATE).getString(KEY_SPOTS, null) ?: return
        try {
            val arr = JSONArray(raw)
            for (i in 0 until arr.length()) {
                val obj = arr.getJSONObject(i)
                savedSpots.add(
                    SavedSpot(
                        name = obj.optString("name", "Spot ${i + 1}"),
                        lat = obj.getDouble("lat"),
                        lon = obj.getDouble("lon")
                    )
                )
            }
        } catch (_: Exception) {
        }
    }

    private fun persistSavedSpots() {
        val arr = JSONArray()
        for (spot in savedSpots) {
            arr.put(
                JSONObject().apply {
                    put("name", spot.name)
                    put("lat", spot.lat)
                    put("lon", spot.lon)
                }
            )
        }
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putString(KEY_SPOTS, arr.toString()).apply()
    }

    private fun saveCurrentSpot() {
        val loc = currentLocation
        if (loc == null) {
            speakNow(t("No GPS fix yet to save spot", "لا توجد إشارة جي بي اس لحفظ المكان"), force = true)
            return
        }
        val n = savedSpots.size + 1
        savedSpots.add(SavedSpot("Spot $n", loc.latitude, loc.longitude))
        persistSavedSpots()
        updateHud()
        speakNow(t("Saved Spot $n", "تم حفظ المكان رقم $n"), force = true)
    }

    private fun announceLocationAndNearestSpot() {
        val loc = currentLocation
        if (loc == null) {
            speakNow(t("GPS location not available yet", "الموقع غير متاح بعد"), force = true)
            return
        }
        val placePart = addressSummary ?: if (speechLang == "ar") {
            String.format(Locale.US, "خط العرض %.4f، خط الطول %.4f", loc.latitude, loc.longitude)
        } else {
            String.format(Locale.US, "latitude %.4f, longitude %.4f", loc.latitude, loc.longitude)
        }
        val spot = savedSpots.lastOrNull()
        val spotPart = if (spot != null) {
            val spotLoc = Location("spot").apply {
                latitude = spot.lat
                longitude = spot.lon
            }
            val meters = loc.distanceTo(spotLoc).toInt()
            val dir = bearingToCardinal(loc.bearingTo(spotLoc))
            val num = savedSpots.indexOf(spot) + 1
            if (speechLang == "ar") ". المكان رقم $num على بعد $meters متر باتجاه $dir"
            else ". ${spot.name} is $meters meters $dir"
        } else {
            ""
        }
        speakNow(t("Location: $placePart$spotPart", "موقعك: $placePart$spotPart"), force = true)
    }

    private fun bearingToCardinal(bearingDeg: Float): String {
        val norm = ((bearingDeg % 360f) + 360f) % 360f
        return when {
            norm < 22.5f || norm >= 337.5f -> t("north", "شمال")
            norm < 67.5f -> t("northeast", "شمال شرق")
            norm < 112.5f -> t("east", "شرق")
            norm < 157.5f -> t("southeast", "جنوب شرق")
            norm < 202.5f -> t("south", "جنوب")
            norm < 247.5f -> t("southwest", "جنوب غرب")
            norm < 292.5f -> t("west", "غرب")
            else -> t("northwest", "شمال غرب")
        }
    }

    private fun reverseGeocodeAsync(location: Location) {
        if (!Geocoder.isPresent()) return
        geoExecutor.execute {
            try {
                val loc = if (speechLang == "ar") Locale.forLanguageTag("ar") else Locale.getDefault()
                val geocoder = Geocoder(this, loc)
                @Suppress("DEPRECATION")
                val list = geocoder.getFromLocation(location.latitude, location.longitude, 1)
                val addr = list?.firstOrNull()
                if (addr != null) {
                    val street = addr.thoroughfare ?: addr.subLocality ?: addr.locality
                    val city = addr.locality ?: addr.subAdminArea
                    addressSummary = listOfNotNull(street, city).distinct().joinToString(", ").ifBlank { null }
                    updateHud()
                }
            } catch (_: Exception) {
            }
        }
    }

    // ================= LIFECYCLE =================
    override fun onResume() {
        super.onResume()
        checkAndStart()
        if (hasCameraPermission()) startCamera()
        if (hasLocationPermission()) startLocationUpdates()
        if (active && !isSpeaking && hasAudioPermission()) startVoiceCommandListening()
    }

    override fun onPause() {
        super.onPause()
        handler.removeCallbacks(restartVoiceRunnable)
        stopLocationUpdates()
        stopVoiceCommandListening()
    }

    override fun onDestroy() {
        active = false
        handler.removeCallbacksAndMessages(null)
        stopLocationUpdates()
        stopVoiceCommandListening()
        recreateSpeechRecognizer()
        stopScan()
        closeGatt()
        analysisExecutor.shutdown()
        audioExecutor.shutdown()
        geoExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
        interpreter?.close()
        super.onDestroy()
    }

    private fun hasCameraPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun hasAudioPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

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
        if (!hasCameraPermission() || !hasLocationPermission() || !hasBlePermissions() || !hasAudioPermission()) {
            connectionState = "Missing permissions.\nGrant Camera, Mic, Location & BT."
            updateHud()
            return
        }
        startCamera()
        startLocationUpdates()
        if (!isSpeaking) startVoiceCommandListening()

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

    // ================= CAMERA + YOLO =================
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

            val midX = ((x1 + x2) / 2f).coerceIn(0f, 1f)
            val zone = when {
                midX < CENTER_MIN_X -> "left"
                midX > CENTER_MAX_X -> "right"
                else -> "center"
            }
            val label = labels.getOrElse(bestClass) { "object" }
            candidates.add(Detection(RectF(x1, y1, x2, y2), midX, areaFrac, zone, label, bestScore))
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

    // ================= WARNINGS & BEEPS =================
    private fun evaluateWarningsAndBeeps(detections: List<Detection>) {
        val now = System.currentTimeMillis()
        val dist = distanceCm
        val isVeryCloseSurface = dist != null && dist in 0f..WALL_DIST_CM

        val centerDet = detections.firstOrNull { it.zone == "center" }
        val confirmedClose = dist != null && dist < CLOSE_DIST_CM
        val centerValid = centerDet != null && (confirmedClose || centerDet.areaFrac >= CENTER_ALONE_MIN_AREA)

        recentCenterHits.addLast(centerValid || isVeryCloseSurface)
        while (recentCenterHits.size > CONFIRM_WINDOW) {
            recentCenterHits.removeFirst()
        }
        val hits = recentCenterHits.count { it }

        val activeDet = when {
            hits >= CONFIRM_HITS && centerDet != null -> centerDet
            isVeryCloseSurface && centerDet == null -> Detection(
                rectNorm = RectF(0.25f, 0.25f, 0.75f, 0.75f),
                midX = 0.5f,
                areaFrac = 0.25f,
                zone = "center",
                label = "wall",
                conf = 1.0f
            )
            else -> detections.firstOrNull { it.zone != "center" }
        }

        val panX = activeDet?.midX ?: 0.5f

        if (dist != null && dist in 0f..BEEP_MAX_CM) {
            val tt = ((dist - BEEP_MIN_CM) / (BEEP_MAX_CM - BEEP_MIN_CM)).coerceIn(0f, 1f)
            val interval = BEEP_FAST_MS + (tt * (BEEP_SLOW_MS - BEEP_FAST_MS)).toLong()
            if (now - lastBeepMs >= interval) {
                lastBeepMs = now
                val freq = if (dist < URGENT_CM) 1320 else 880
                playSpatialTone(freq, 70, panX)
            }
        }

        if (currentMode == 1 || currentMode == 5) {
            val uncertain = activeDet == null && hits > 0
            if (!uncertain && !isSpeaking) {
                val phrase = when {
                    activeDet != null -> {
                        val objName = if (activeDet.label == "wall") {
                            t("wall", "جدار")
                        } else {
                            activeDet.label
                        }
                        val posPhrase = when (activeDet.zone) {
                            "left" -> t("$objName on the left", "$objName على يسارك")
                            "right" -> t("$objName on the right", "$objName على يمينك")
                            else -> t("$objName ahead", "$objName أمامك")
                        }
                        val distPhrase = if (dist != null && dist > 0f) {
                            val cm = dist.roundToInt()
                            if (speechLang == "ar") "، المسافة $cm سم" else ", $cm cm"
                        } else {
                            ""
                        }
                        val avoidPhrase = when (activeDet.zone) {
                            "left" -> t(", turn right", "، اتجه يميناً")
                            "right" -> t(", turn left", "، اتجه يساراً")
                            else -> {
                                val hasLeft = detections.any { it.zone == "left" }
                                val hasRight = detections.any { it.zone == "right" }
                                when {
                                    !hasRight -> t(", turn right", "، اتجه يميناً")
                                    !hasLeft -> t(", turn left", "، اتجه يساراً")
                                    else -> t(", stop and turn around", "، توقف واستدر")
                                }
                            }
                        }
                        "$posPhrase$distPhrase$avoidPhrase"
                    }
                    !connected -> t("Distance sensor not connected", "حساس المسافة غير متصل")
                    else -> t("Path clear", "الطريق خالي")
                }

                val sinceMs = now - lastSpokenMs
                val changed = phrase != lastPhrase
                if ((changed && sinceMs >= CHANGE_MIN_GAP_MS) || sinceMs >= SPEAK_INTERVAL_MS) {
                    lastSpokenMs = now
                    lastPhrase = phrase
                    speakNow(phrase)
                }
            }
        }
    }

    private fun playSpatialTone(freqHz: Int, durationMs: Int, panNorm: Float) {
        audioExecutor.execute {
            try {
                val clampedPan = panNorm.coerceIn(0f, 1f)
                val leftGain = (1f - clampedPan * 0.85f).coerceIn(0.15f, 1.0f) * 0.25f
                val rightGain = (0.15f + clampedPan * 0.85f).coerceIn(0.15f, 1.0f) * 0.25f

                val sampleRate = 22050
                val numSamples = (sampleRate * durationMs) / 1000
                val stereoSamples = ShortArray(numSamples * 2)

                for (i in 0 until numSamples) {
                    val angle = 2.0 * PI * i * freqHz / sampleRate
                    val env = 1.0 - (i.toDouble() / numSamples)
                    val wave = sin(angle) * Short.MAX_VALUE * env
                    stereoSamples[i * 2] = (wave * leftGain).toInt().toShort()
                    stereoSamples[i * 2 + 1] = (wave * rightGain).toInt().toShort()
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
                            .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                            .build()
                    )
                    .setBufferSizeInBytes(stereoSamples.size * 2)
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build()
                track.write(stereoSamples, 0, stereoSamples.size)
                track.play()
                Thread.sleep((durationMs + 25).toLong())
                track.stop()
                track.release()
            } catch (_: Exception) {
            }
        }
    }

    // ================= MODES =================
    private fun applyButtonMode(rawMode: Int) {
        val mode = when (rawMode) {
            1, 2, 3, 4, 5 -> rawMode
            else -> ((rawMode - 1).mod(5)) + 1
        }
        handler.removeCallbacks(returnToBaseRunnable)
        currentMode = mode
        if (mode == 1 || mode == 4) baseMode = mode
        modeText = modeLabel(mode)
        lastPhrase = ""
        refreshControls()
        updateHud()

        when (mode) {
            1 -> speakNow(t("Walk mode", "وضع المشي"), force = true)
            2 -> {
                announceLocationAndNearestSpot()
                handler.postDelayed(returnToBaseRunnable, RETURN_TO_BASE_MS)
            }
            3 -> {
                saveCurrentSpot()
                handler.postDelayed(returnToBaseRunnable, RETURN_TO_BASE_MS)
            }
            4 -> speakNow(t("Beeps only mode", "وضع التنبيهات الصوتية فقط"), force = true)
            else -> {
                val target = navTargetLabel ?: savedSpots.lastOrNull()?.name
                if (target != null) {
                    startNavigation(target)
                } else {
                    speakNow(
                        t("Navigation mode. Say navigate to a place or spot.", "وضع الملاحة. قل وديني إلى مكان."),
                        force = true
                    )
                }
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
            val spotSummary = savedSpots.lastOrNull()?.let { " | Saved: ${it.name}" } ?: ""
            hudText.text = buildString {
                append("BLE: $connectionState | Dist: $distanceText | $modeText$spotSummary")
                append("\nYOLO $modelName (${inferMs.toInt()} ms): $detSummary | $voiceStatusText")
                append("\n$gpsText")
                if (addressSummary != null) append(" — $addressSummary")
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
                    runOnUiThread { applyButtonMode(mode) }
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
        handler.removeCallbacks(reconnectRunnable)
        handler.postDelayed(reconnectRunnable, 2000L)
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