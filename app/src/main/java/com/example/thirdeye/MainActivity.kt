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
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.media.MediaPlayer
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import android.os.SystemClock
import android.os.VibrationEffect
import android.os.Vibrator
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.view.KeyEvent
import android.view.View
import android.view.ViewGroup
import android.location.Geocoder
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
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
import java.util.concurrent.atomic.AtomicBoolean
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

private fun norm(s: String): String =
    s.lowercase(Locale.ROOT).replace(Regex("\\s+"), " ").trim()

data class SavedSpot(
    val name: String,
    val lat: Double,
    val lon: Double
)

class MainActivity : AppCompatActivity(), TextToSpeech.OnInitListener {

    companion object {
        val SERVICE_UUID: UUID = UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
        val DIST_UUID: UUID    = UUID.fromString("6e400002-b5a3-f393-e0a9-e50e24dcca9e")
        val BUTTON_UUID: UUID  = UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e")
        val CCCD_UUID: UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

        private val MODEL_CANDIDATES = listOf("yolo26s.tflite", "yolov8s.tflite", "yolov8n.tflite")
        private const val DEPTH_MODEL_ASSET = "midas_small_256_fp16.tflite"
        private const val DEPTH_INTERVAL_MS = 500L
        private const val DEPTH_STALE_MS = 3500L

        private const val STOP_CM = 100f          // spoken "Path blocked"
        private const val WALL_SOUND_CM = 30f     // optional res/raw/wall_alert.mp3
        private const val TILT_MIN_DEG = 10f      // camera should point at least this far down

        private const val LABELS_FILE = "labels.txt"
        private const val IMG_SIZE = 416
        private const val NUM_CLASSES = 80
        private const val NUM_BOXES = 3549

        private const val PREFS_NAME = "thirdeye_prefs"

        private const val CONF_THRESHOLD = 0.45f
        private const val IOU_THRESHOLD = 0.45f
        private const val MIN_AREA_FRAC = 0.025f
        private const val CENTER_MIN_X = 0.28f
        private const val CENTER_MAX_X = 0.72f
        private const val CENTER_ALONE_MIN_AREA = 0.09f

        private const val WALL_DIST_CM = 45.0f
        private const val CLOSE_DIST_CM = 150.0f
        private const val URGENT_CM = 150.0f

        // Calm 3.5-second cadence
        private const val SPEAK_INTERVAL_MS = 3500L
        private const val CHANGE_MIN_GAP_MS = 3500L
        private const val RETURN_TO_BASE_MS = 6000L
        private const val CONFIRM_WINDOW = 4
        private const val CONFIRM_HITS = 2

        private const val BEEP_MAX_CM = 150.0f
        private const val BEEP_MIN_CM = 30.0f
        private const val BEEP_SLOW_MS = 700L
        private const val BEEP_FAST_MS = 160L
        private const val BLOCKED_REPEAT_MS = 3500L
        private const val SIDE_MIN_AREA = 0.03f
        private const val SIDE_CONFIRM_HITS = 2
        private const val SPEECH_PAUSE_AUTO_RESUME_MS = 60_000L
        private const val DARK_LUMA = 55f
        private const val TORCH_RETEST_MS = 45_000L
        private const val WIDE_ZOOM_TARGET = 0.5f
        private const val SENSOR_WARN_EVERY_MS = 30_000L

        private const val VOICE_LOCALE = "en-US"
    }

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: DetectionOverlayView
    private lateinit var hudText: TextView
    private val modeButtons = mutableListOf<Button>()
    private lateinit var talkButton: Button
    private lateinit var lightButton: Button
    private var camera: androidx.camera.core.Camera? = null

    @Volatile private var speechPaused = false
    private var speechPausedAtMs = 0L
    @Volatile private var speakingUrgentUntil = 0L
    private var lastBlockedSpokenMs = 0L
    private var lastSensorWarnMs = 0L
    private var lastSpokenSaved = ""
    private val recentLeftHits = ArrayDeque<Boolean>()
    private val recentRightHits = ArrayDeque<Boolean>()
    private var torchMode = 0            // 0 = auto, 1 = on, 2 = off
    private var torchOn = false
    private var torchTesting = false
    private var torchTestEndMs = 0L
    private var nextTorchTestMs = 0L
    private var darkSinceMs = 0L
    @Volatile private var lastLuma = 0f
    private var zoomText = "Zoom: --"
    private var lastBatteryCheckMs = 0L
    private var hudHidden = false
    private var controlsBar: View? = null
    private var wallPlayer: MediaPlayer? = null
    private var lastWallSoundMs = 0L
    private var stopReadings = 0
    @Volatile private var lastDepthResultMs = 0L
    @Volatile private var lastSeenLabel: String? = null
    @Volatile private var lastSeenMs = 0L
    private var flatSinceMs = 0L
    private var lastTiltSpokenMs = 0L
    private var voicePitch = 0.90f       // slightly deeper Jarvis-like calm tone
    private var voiceRate = 0.95f        // calm, composed pace
    private var batteryWarned = false

    private val handler = Handler(Looper.getMainLooper())
    private val analysisExecutor = Executors.newSingleThreadExecutor()
    private val depthExecutor = Executors.newSingleThreadExecutor()
    private val audioExecutor = Executors.newSingleThreadExecutor()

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

    private var interpreter: Interpreter? = null
    private var modelName = "none"
    private var lastModelError: String? = null

    private var depthEstimator: DepthEstimator? = null
    private var depthModelStatus = "not loaded"
    private val depthBusy = AtomicBoolean(false)
    @Volatile private var lastDepthRunMs = 0L
    @Volatile private var latestClearLane: ClearLane = ClearLane.CENTER
    @Volatile private var depthInferMs: Float = 0f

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
    private var voiceStatusText = "Voice: idle"
    private var clientErrorStreak = 0
    private val recentCenterHits = ArrayDeque<Boolean>()
    private var lastSpokenMs: Long = 0L
    private var lastPhrase: String = ""
    private var lastBeepMs: Long = 0L

    private val kwWalk = listOf("walk mode", "walk", "mode 1", "mode one").map { norm(it) }
    private val kwBeeps = listOf("beeps only", "beep mode", "quiet mode", "mute", "mode 4", "mode four").map { norm(it) }
    private val kwWhatAhead = listOf(
        "what is in front of me", "whats in front of me", "what's ahead", "what do you see",
        "mode 7", "mode seven"
    ).map { norm(it) }
    private val kwContinue = listOf("continue", "resume", "go on", "talk again").map { norm(it) }
    private val kwTorchOn = listOf("flashlight on", "torch on", "light on", "turn on the light").map { norm(it) }
    private val kwTorchOff = listOf("flashlight off", "torch off", "light off", "turn off the light").map { norm(it) }
    private val kwTorchAuto = listOf("flashlight auto", "light auto", "auto light").map { norm(it) }
    private val stopExact = setOf("stop", "stop talking", "quiet", "pause", "silence", "shut up")
        .map { norm(it) }.toSet()
    private val kwHide = listOf("hide screen", "hide hud", "camera only", "mode 8", "mode eight").map { norm(it) }
    private val kwShow = listOf("show screen", "show hud").map { norm(it) }
    private val kwVoice = listOf("change voice", "another voice").map { norm(it) }
    private val kwFaster = listOf("speak faster", "talk faster").map { norm(it) }
    private val kwSlower = listOf("speak slower", "talk slower").map { norm(it) }
    private val kwRepeat = listOf("repeat", "say again", "what did you say").map { norm(it) }
    private val kwBattery = listOf("battery").map { norm(it) }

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
        if (active && canListenNow() && hasAudioPermission()) {
            startVoiceCommandListening()
        }
    }
    private val returnToBaseRunnable = Runnable {
        if (currentMode == 7) {
            currentMode = baseMode
            modeText = modeLabel(currentMode)
            lastPhrase = ""
            refreshControls()
            updateHud()
        }
    }

    private val neededPermissions: Array<String>
        get() {
            val list = mutableListOf(
                Manifest.permission.CAMERA,
                Manifest.permission.RECORD_AUDIO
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
    private fun modeLabel(mode: Int): String = when (mode) {
        1 -> "M1:Walk"
        4 -> "M4:BeepsOnly"
        7 -> "M7:WhatAhead"
        8 -> "M8:Hide"
        else -> "M1:Walk"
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
        val scroll = HorizontalScrollView(this).apply { isFillViewport = true }
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val defs = listOf(
            Triple(1, "M1\nWalk", "Mode 1, walk"),
            Triple(4, "M4\nBeeps", "Mode 4, beeps only"),
            Triple(7, "M7\nAhead", "Mode 7, what is in front of me"),
            Triple(8, "M8\nHide", "Mode 8, hide the screen text")
        )
        for ((mode, label, desc) in defs) {
            val b = Button(this).apply {
                text = label
                isAllCaps = false
                textSize = 13f
                setTextColor(Color.WHITE)
                contentDescription = desc
                layoutParams = LinearLayout.LayoutParams(dp(88), dp(78)).apply { setMargins(dp(3), dp(3), dp(3), dp(3)) }
                setOnClickListener { applyButtonMode(mode) }
            }
            modeButtons.add(b)
            row.addView(b)
        }
        scroll.addView(row)

        val row2 = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        talkButton = Button(this).apply {
            isAllCaps = false
            textSize = 16f
            setTextColor(Color.WHITE)
            contentDescription = "Stop or continue talking"
            layoutParams = LinearLayout.LayoutParams(0, dp(64), 2f).apply { setMargins(dp(3), dp(4), dp(3), dp(3)) }
            setOnClickListener { toggleSpeechPause() }
        }
        lightButton = Button(this).apply {
            isAllCaps = false
            textSize = 14f
            setTextColor(Color.WHITE)
            setBackgroundColor(0xFF6D4C41.toInt())
            contentDescription = "Flashlight mode"
            layoutParams = LinearLayout.LayoutParams(0, dp(64), 1f).apply { setMargins(dp(3), dp(4), dp(3), dp(3)) }
            setOnClickListener { cycleTorchMode() }
        }
        row2.addView(talkButton)
        row2.addView(lightButton)
        bar.addView(scroll)
        bar.addView(row2)
        return bar
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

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
        root.addView(buildControls().also { controlsBar = it })
        overlayView.setOnClickListener { if (hudHidden) setHudHidden(false) }
        setContentView(root)
        refreshControls()

        tts = TextToSpeech(this, this)
        loadModelAndLabels()
        loadDepthEstimator()

        btAdapter = (getSystemService(BLUETOOTH_SERVICE) as BluetoothManager).adapter
        permissionLauncher.launch(neededPermissions)
    }

    private fun loadDepthEstimator() {
        try {
            depthEstimator = DepthEstimator(this, DEPTH_MODEL_ASSET)
            depthModelStatus = "loaded"
            Log.i("ThirdEye", "Loaded depth model: $DEPTH_MODEL_ASSET")
        } catch (t: Throwable) {
            depthEstimator = null
            depthModelStatus = "off (BLE+YOLO)"
            Log.e("ThirdEye", "Failed loading depth model $DEPTH_MODEL_ASSET", t)
        }
    }

    private fun applyTtsVoice(): Boolean {
        val engine = tts ?: return false
        val ukResult = engine.setLanguage(Locale.UK)
        if (ukResult == TextToSpeech.LANG_MISSING_DATA || ukResult == TextToSpeech.LANG_NOT_SUPPORTED) {
            engine.setLanguage(Locale.US)
        }
        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        voicePitch = prefs.getFloat("pitch", 0.90f)
        voiceRate = prefs.getFloat("rate", 0.95f)
        try {
            val saved = prefs.getString("voice_en", null)
            val voices = offlineVoices()
            val chosen = voices.firstOrNull { it.name == saved }
                ?: voices.firstOrNull { it.locale.country.equals("GB", ignoreCase = true) }
            chosen?.let { engine.voice = it }
        } catch (_: Throwable) {}
        engine.setPitch(voicePitch)
        engine.setSpeechRate(voiceRate)
        return true
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            val engine = tts
            applyTtsVoice()
            engine?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) { isSpeaking = true }
                override fun onDone(utteranceId: String?) {
                    isSpeaking = false
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 600L)
                }
                @Deprecated("Deprecated in Android")
                override fun onError(utteranceId: String?) {
                    isSpeaking = false
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 800L)
                }
            })
            ttsReady = true
            lastSpokenMs = System.currentTimeMillis()
            refreshControls()
            speakNow("ThirdEye online, sir. All systems standing by.", force = true)
        }
    }

    // ---------- Stop / Continue Talking ----------
    private fun pauseSpeech() {
        speechPaused = true
        speechPausedAtMs = SystemClock.elapsedRealtime()
        try { tts?.stop() } catch (_: Throwable) {}
        isSpeaking = false
        playSpatialTone(600, 90, 0.5f)
        refreshControls(); updateHud()
        handler.removeCallbacks(restartVoiceRunnable)
        handler.postDelayed(restartVoiceRunnable, 300L)
    }

    private fun resumeSpeech() {
        speechPaused = false
        lastPhrase = ""
        lastSpokenMs = 0L
        playSpatialTone(900, 70, 0.5f)
        refreshControls(); updateHud()
        speakNow("Back online.", force = true)
    }

    private fun toggleSpeechPause() { if (speechPaused) resumeSpeech() else pauseSpeech() }

    private fun headphonesConnected(): Boolean = try {
        (getSystemService(AUDIO_SERVICE) as AudioManager)
            .getDevices(AudioManager.GET_DEVICES_OUTPUTS).any {
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP
            }
    } catch (_: Throwable) { false }

    private fun canListenNow() = !isSpeaking || headphonesConnected()

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_DOWN || keyCode == KeyEvent.KEYCODE_VOLUME_UP) {
            event?.startTracking()
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyLongPress(keyCode: Int, event: KeyEvent?): Boolean = when (keyCode) {
        KeyEvent.KEYCODE_VOLUME_DOWN -> { pauseSpeech(); true }
        KeyEvent.KEYCODE_VOLUME_UP -> { resumeSpeech(); true }
        else -> super.onKeyLongPress(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        if ((keyCode == KeyEvent.KEYCODE_VOLUME_DOWN || keyCode == KeyEvent.KEYCODE_VOLUME_UP) &&
            ((event?.flags ?: 0) and KeyEvent.FLAG_CANCELED_LONG_PRESS) == 0
        ) {
            (getSystemService(AUDIO_SERVICE) as AudioManager).adjustStreamVolume(
                AudioManager.STREAM_MUSIC,
                if (keyCode == KeyEvent.KEYCODE_VOLUME_UP) AudioManager.ADJUST_RAISE else AudioManager.ADJUST_LOWER,
                AudioManager.FLAG_SHOW_UI
            )
            return true
        }
        return super.onKeyUp(keyCode, event)
    }

    // ---------- Flashlight ----------
    private fun setTorch(on: Boolean) {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        torchOn = on
        try { cam.cameraControl.enableTorch(on) } catch (_: Throwable) {}
        refreshControls()
    }

    private fun setTorchMode(mode: Int) {
        torchMode = mode
        torchTesting = false
        darkSinceMs = 0L
        when (mode) {
            1 -> setTorch(true)
            2 -> setTorch(false)
            else -> nextTorchTestMs = SystemClock.elapsedRealtime() + TORCH_RETEST_MS
        }
        refreshControls()
        speakNow(
            when (mode) {
                1 -> "Torch engaged."
                2 -> "Torch offline."
                else -> "Torch set to automatic."
            }, force = true
        )
    }

    private fun cycleTorchMode() = setTorchMode((torchMode + 1) % 3)

    private fun sampleLuma(bmp: Bitmap): Float {
        val stepX = max(1, bmp.width / 16)
        val stepY = max(1, bmp.height / 16)
        var sum = 0.0
        var n = 0
        var y = stepY / 2
        while (y < bmp.height) {
            var x = stepX / 2
            while (x < bmp.width) {
                val p = bmp.getPixel(x, y)
                sum += 0.299 * ((p shr 16) and 0xFF) + 0.587 * ((p shr 8) and 0xFF) + 0.114 * (p and 0xFF)
                n++
                x += stepX
            }
            y += stepY
        }
        return if (n == 0) 0f else (sum / n).toFloat()
    }

    private fun updateTorchFromFrame(bmp: Bitmap) {
        val luma = sampleLuma(bmp)
        lastLuma = luma
        if (torchMode != 0) return
        val now = SystemClock.elapsedRealtime()
        if (torchTesting) {
            if (now >= torchTestEndMs) {
                torchTesting = false
                nextTorchTestMs = now + TORCH_RETEST_MS
                setTorch(luma < DARK_LUMA * 1.4f)
            }
            return
        }
        if (!torchOn) {
            if (luma < DARK_LUMA) {
                if (darkSinceMs == 0L) darkSinceMs = now
                if (now - darkSinceMs >= 2500L) {
                    darkSinceMs = 0L
                    nextTorchTestMs = now + TORCH_RETEST_MS
                    setTorch(true)
                    speakNow("Low light detected. Turning on the torch.")
                }
            } else darkSinceMs = 0L
        } else if (now >= nextTorchTestMs) {
            torchTesting = true
            torchTestEndMs = now + 1500L
            setTorch(false)
        }
    }

    // ---------- 0.5x Wide View ----------
    private fun applyWideZoom() {
        val cam = camera ?: return
        val live = cam.cameraInfo.zoomState
        live.observe(this, object : androidx.lifecycle.Observer<androidx.camera.core.ZoomState> {
            override fun onChanged(value: androidx.camera.core.ZoomState) {
                live.removeObserver(this)
                val minZ = value.minZoomRatio
                val target = max(minZ, WIDE_ZOOM_TARGET)
                try { cam.cameraControl.setZoomRatio(target) } catch (_: Throwable) {}
                zoomText = if (minZ < 0.99f) "Zoom ${"%.1f".format(Locale.US, target)}x"
                           else "Zoom 1.0x (no wide lens)"
                updateHud()
            }
        })
    }

    // ---------- Haptics & Battery ----------
    @Suppress("DEPRECATION")
    private fun vibrateWarning() {
        try {
            val v = getSystemService(VIBRATOR_SERVICE) as? Vibrator ?: return
            if (Build.VERSION.SDK_INT >= 26) v.vibrate(VibrationEffect.createOneShot(250, VibrationEffect.DEFAULT_AMPLITUDE))
            else v.vibrate(250)
        } catch (_: Throwable) {}
    }

    private fun batteryPercent(): Int =
        (getSystemService(BATTERY_SERVICE) as android.os.BatteryManager)
            .getIntProperty(android.os.BatteryManager.BATTERY_PROPERTY_CAPACITY)

    private fun announceBattery() {
        val p = batteryPercent()
        speakNow("Power level is at $p percent.", force = true)
    }

    private fun checkBattery(tick: Long) {
        if (tick - lastBatteryCheckMs < 60_000L) return
        lastBatteryCheckMs = tick
        val p = batteryPercent()
        if (p in 1..15 && !batteryWarned) {
            batteryWarned = true
            speakNow("Power critical. Battery at $p percent.", urgent = true)
        }
        if (p > 25) batteryWarned = false
    }

    private fun refreshControls() {
        val defs = listOf(1, 4, 7, 8)
        runOnUiThread {
            modeButtons.forEachIndexed { i, b ->
                val modeVal = defs.getOrElse(i) { 1 }
                b.setBackgroundColor(if (currentMode == modeVal) 0xFF2E7D32.toInt() else 0xFF424242.toInt())
            }
            if (::talkButton.isInitialized) {
                talkButton.text = if (speechPaused) "▶ CONTINUE" else "■ STOP TALKING"
                talkButton.setBackgroundColor(if (speechPaused) 0xFFC62828.toInt() else 0xFF2E7D32.toInt())
            }
            if (::lightButton.isInitialized) {
                lightButton.text = when (torchMode) {
                    1 -> "Light: ON"
                    2 -> "Light: OFF"
                    else -> if (torchOn) "Light: AUTO (on)" else "Light: AUTO"
                }
            }
        }
    }

    private fun speakNow(text: String, force: Boolean = false, urgent: Boolean = false) {
        if (!force && currentMode == 4) return
        if (!force && !urgent && speechPaused) return
        val engine = tts ?: return
        if (!ttsReady) return
        lastSpokenSaved = text
        handler.removeCallbacks(restartVoiceRunnable)
        if (!headphonesConnected()) stopVoiceCommandListening()
        if (urgent) speakingUrgentUntil = SystemClock.elapsedRealtime() + 2500L
        isSpeaking = true
        engine.setPitch(voicePitch)
        engine.setSpeechRate(voiceRate)
        engine.speak(text, TextToSpeech.QUEUE_FLUSH, null, "thirdeye_${System.currentTimeMillis()}")
    }

    private fun recreateSpeechRecognizer() {
        try { speechRecognizer?.destroy() } catch (_: Exception) {}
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
                    clientErrorStreak = 0
                    voiceStatusText = "Voice: listening (EN)"
                    updateHud()
                }
                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() { listeningForVoice = false }
                override fun onError(error: Int) {
                    listeningForVoice = false
                    handler.removeCallbacks(restartVoiceRunnable)
                    if (!active) {
                        voiceStatusText = "Voice: paused"
                        updateHud()
                        return
                    }
                    voiceStatusText = "Voice: retry ($error)"
                    val delayMs = when (error) {
                        SpeechRecognizer.ERROR_CLIENT,
                        SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> {
                            clientErrorStreak++
                            if (clientErrorStreak >= 3) {
                                voiceStatusText = "Voice: backoff ($error)"
                                updateHud()
                                handler.postDelayed(restartVoiceRunnable, 5000L)
                                return
                            }
                            if (clientErrorStreak == 2) recreateSpeechRecognizer()
                            minOf(4000L, 1000L * clientErrorStreak)
                        }
                        SpeechRecognizer.ERROR_NO_MATCH,
                        SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> {
                            clientErrorStreak = 0
                            1200L
                        }
                        else -> {
                            clientErrorStreak++
                            minOf(6000L, 1500L * clientErrorStreak)
                        }
                    }
                    updateHud()
                    handler.postDelayed(restartVoiceRunnable, delayMs)
                }
                override fun onResults(results: Bundle?) {
                    listeningForVoice = false
                    clientErrorStreak = 0
                    voiceStatusText = "Voice: idle"
                    val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()
                    handleVoiceCommand(matches)
                    updateHud()
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, 900L)
                }
                override fun onPartialResults(partialResults: Bundle?) {
                    val first = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull() ?: return
                    if (!speechPaused && isStopWord(first)) pauseSpeech()
                }
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })
        }
    }

    private fun forceStartVoiceListening() {
        handler.removeCallbacks(restartVoiceRunnable)
        if (tts?.isSpeaking == true || isSpeaking) {
            tts?.stop()
            isSpeaking = false
        }
        listeningForVoice = false
        clientErrorStreak = 0
        runOnUiThread {
            try { speechRecognizer?.cancel() } catch (_: Throwable) {}
            handler.postDelayed({ startVoiceCommandListening() }, 150L)
        }
    }

    @SuppressLint("MissingPermission")
    private fun startVoiceCommandListening() {
        if (!active || !canListenNow() || listeningForVoice || !hasAudioPermission()) return
        runOnUiThread {
            if (!active || !canListenNow() || listeningForVoice) return@runOnUiThread
            try {
                setupSpeechRecognizerIfNeeded()
                val sr = speechRecognizer ?: return@runOnUiThread
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, VOICE_LOCALE)
                    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                    putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 5)
                }
                listeningForVoice = true
                voiceStatusText = "Voice: starting..."
                updateHud()
                sr.startListening(intent)
            } catch (e: Exception) {
                listeningForVoice = false
                clientErrorStreak++
                recreateSpeechRecognizer()
                voiceStatusText = "Voice err: ${e.message}"
                updateHud()
                if (active) {
                    handler.removeCallbacks(restartVoiceRunnable)
                    handler.postDelayed(restartVoiceRunnable, minOf(6000L, 2000L * clientErrorStreak))
                }
            }
        }
    }

    private fun stopVoiceCommandListening() {
        listeningForVoice = false
        runOnUiThread {
            try { speechRecognizer?.cancel() } catch (_: Exception) {}
        }
    }

    private fun hit(text: String, keywords: List<String>): Boolean = keywords.any { it in text }

    private fun handleVoiceCommand(matches: List<String>): Boolean {
        if (matches.isEmpty()) return false
        if (matches.any { isStopWord(it) }) {
            if (!speechPaused) pauseSpeech()
            return true
        }
        val all = norm(matches.joinToString(" "))
        if (all.isBlank()) return false
        return when {
            hit(all, kwHide) -> { setHudHidden(true); true }
            hit(all, kwShow) -> { setHudHidden(false); true }
            hit(all, kwVoice) -> { nextVoice(); true }
            hit(all, kwFaster) -> { changeRate(0.12f); true }
            hit(all, kwSlower) -> { changeRate(-0.12f); true }
            hit(all, kwContinue) -> { resumeSpeech(); true }
            hit(all, kwTorchOff) -> { setTorchMode(2); true }
            hit(all, kwTorchAuto) -> { setTorchMode(0); true }
            hit(all, kwTorchOn) -> { setTorchMode(1); true }
            hit(all, kwRepeat) -> { speakNow(lastSpokenSaved.ifBlank { "Nothing to repeat, sir." }, force = true); true }
            hit(all, kwBattery) -> { announceBattery(); true }
            hit(all, kwWhatAhead) -> { applyButtonMode(7); true }
            hit(all, kwBeeps) -> { applyButtonMode(4); true }
            hit(all, kwWalk) -> { applyButtonMode(1); true }
            else -> false
        }
    }

    private fun announceObjectsAhead() {
        val dets = latestDetections
        val distPart = distanceCm?.takeIf { it > 0f }?.let { ", about ${it.roundToInt()} centimeters" } ?: ""
        if (dets.isEmpty()) {
            val last = lastSeenLabel
            if (last == null) {
                speakNow("Nothing clear in sight$distPart.", force = true)
            } else {
                val secs = (SystemClock.elapsedRealtime() - lastSeenMs) / 1000
                speakNow("Nothing ahead now. Last object was a $last, $secs seconds ago$distPart.", force = true)
            }
            return
        }
        val summary = dets.take(3).joinToString(", ") { det ->
            val zone = when (det.zone) {
                "left" -> "on the left"
                "right" -> "on the right"
                else -> "ahead"
            }
            "${det.label} $zone"
        }
        speakNow("I detect $summary$distPart.", force = true)
    }

    private fun loadModelAndLabels() {
        try {
            labels = assets.open(LABELS_FILE).bufferedReader().readLines().map { it.trim() }.filter { it.isNotEmpty() }
        } catch (_: Exception) { labels = emptyList() }
        val errors = mutableListOf<String>()
        for (name in MODEL_CANDIDATES) {
            try {
                val afd = assets.openFd(name)
                FileInputStream(afd.fileDescriptor).use { fis ->
                    val mapped = fis.channel.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                    interpreter = Interpreter(mapped, Interpreter.Options().apply { numThreads = 4 })
                }
                modelName = name
                lastModelError = null
                Log.i("ThirdEye", "Loaded model: $name")
                return
            } catch (t: Throwable) {
                errors.add("$name: ${t.javaClass.simpleName}: ${t.message}")
                Log.e("ThirdEye", "Failed loading $name", t)
            }
        }
        lastModelError = errors.lastOrNull() ?: "no candidates tried"
        connectionState = "Model load error: no model in assets"
        updateHud()
    }

    override fun onResume() {
        super.onResume()
        val sm = getSystemService(SENSOR_SERVICE) as SensorManager
        (sm.getDefaultSensor(Sensor.TYPE_GRAVITY) ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER))?.let {
            sm.registerListener(tiltListener, it, SensorManager.SENSOR_DELAY_NORMAL)
        }
        checkAndStart()
        if (hasCameraPermission()) startCamera()
        if (active && hasAudioPermission()) forceStartVoiceListening()
    }

    override fun onPause() {
        super.onPause()
        (getSystemService(SENSOR_SERVICE) as SensorManager).unregisterListener(tiltListener)
        handler.removeCallbacks(restartVoiceRunnable)
        stopVoiceCommandListening()
    }

    override fun onDestroy() {
        wallPlayer?.release(); wallPlayer = null
        active = false
        handler.removeCallbacks(beepTickerRunnable)
        handler.removeCallbacksAndMessages(null)
        stopVoiceCommandListening()
        recreateSpeechRecognizer()
        stopScan()
        closeGatt()
        analysisExecutor.shutdown()
        depthExecutor.shutdown()
        audioExecutor.shutdown()
        tts?.stop()
        tts?.shutdown()
        interpreter?.close()
        depthEstimator?.close()
        super.onDestroy()
    }

    private fun hasCameraPermission() = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    private fun hasAudioPermission() = ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    private fun hasBlePermissions(): Boolean {
        if (Build.VERSION.SDK_INT < 31) return true
        return listOf(Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_CONNECT)
            .all { ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED }
    }

    private fun checkAndStart() {
        if (!hasCameraPermission() || !hasBlePermissions() || !hasAudioPermission()) {
            connectionState = "Missing permissions.\nGrant Camera, Mic & BT."
            updateHud()
            return
        }
        startCamera()
        if (hasAudioPermission()) forceStartVoiceListening()
        val adapter = btAdapter
        if (adapter == null || !adapter.isEnabled) {
            connectionState = "Bluetooth is OFF.\nTurn it on to connect."
            updateHud()
            return
        }
        if (!active) {
            active = true
            startScan()
            handler.removeCallbacks(beepTickerRunnable)
            handler.post(beepTickerRunnable)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val cameraProvider = providerFuture.get()
                val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(analysisExecutor) { processCameraFrame(it) }
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                applyWideZoom()
                torchOn = false
                if (torchMode == 1) setTorch(true)
            } catch (e: Exception) {
                connectionState = "Camera error: ${e.message}"
                updateHud()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processCameraFrame(imageProxy: ImageProxy) {
        try {
            val t0 = System.nanoTime()
            val rawBitmap = Bitmap.createBitmap(imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888)
            rawBitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)
            val rotation = imageProxy.imageInfo.rotationDegrees
            val uprightBitmap = if (rotation != 0) {
                Bitmap.createBitmap(
                    rawBitmap, 0, 0, rawBitmap.width, rawBitmap.height,
                    Matrix().apply { postRotate(rotation.toFloat()) }, true
                ).also { if (it != rawBitmap) rawBitmap.recycle() }
            } else rawBitmap

            updateTorchFromFrame(uprightBitmap)
            scheduleDepthIfDue(uprightBitmap)

            val interp = interpreter
            if (interp == null) {
                uprightBitmap.recycle()
                evaluateWarningsAndBeeps(emptyList())
                updateHud()
                return
            }

            val scaledBitmap = Bitmap.createScaledBitmap(uprightBitmap, IMG_SIZE, IMG_SIZE, true)
            if (scaledBitmap != uprightBitmap) uprightBitmap.recycle()
            fillNchwBuffer(scaledBitmap)
            scaledBitmap.recycle()
            val detections = runYoloInference(interp)
            latestDetections = detections
            detections.maxByOrNull { it.areaFrac }?.let {
                lastSeenLabel = it.label
                lastSeenMs = SystemClock.elapsedRealtime()
            }
            inferMs = (System.nanoTime() - t0) / 1_000_000f
            evaluateWarningsAndBeeps(detections)
            overlayView.updateDetections(detections)
            updateHud()
        } finally {
            imageProxy.close()
        }
    }

    private fun scheduleDepthIfDue(uprightBitmap: Bitmap) {
        if (currentMode != 1) return
        val estimator = depthEstimator ?: return
        val now = SystemClock.elapsedRealtime()
        if (now - lastDepthRunMs < DEPTH_INTERVAL_MS) return
        if (!depthBusy.compareAndSet(false, true)) return

        val snap = uprightBitmap.copy(Bitmap.Config.ARGB_8888, false)
        depthExecutor.execute {
            try {
                val d0 = System.nanoTime()
                val lane = estimator.findClearLane(snap)
                latestClearLane = lane
                lastDepthResultMs = SystemClock.elapsedRealtime()
                depthInferMs = (System.nanoTime() - d0) / 1_000_000f
                depthModelStatus = "ok"
            } catch (t: Throwable) {
                depthModelStatus = "runErr: ${t.javaClass.simpleName}"
                Log.e("ThirdEye", "Depth inference failed", t)
            } finally {
                snap.recycle()
                lastDepthRunMs = SystemClock.elapsedRealtime()
                depthBusy.set(false)
            }
        }
    }

    private fun runYoloInference(interp: Interpreter): List<Detection> {
        val shape = interp.getOutputTensor(0).shape()
        return if (shape.size == 3 && shape[2] == 6) {
            val endToEndOut = Array(1) { Array(shape[1]) { FloatArray(6) } }
            interp.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to endToEndOut))
            decodeEndToEndOutput(endToEndOut[0])
        } else {
            interp.runForMultipleInputsOutputs(arrayOf(inputBuffer), mapOf(0 to outputArray))
            decodeYolov8Output(outputArray[0])
        }
    }

    private fun decodeEndToEndOutput(rows: Array<FloatArray>): List<Detection> {
        val candidates = ArrayList<Detection>()
        for (row in rows) {
            val score = row[4]
            val clsIdx = row[5].toInt()
            if (score < CONF_THRESHOLD || clsIdx !in 0 until NUM_CLASSES) continue
            val maxCoord = max(max(row[0], row[1]), max(row[2], row[3]))
            val scale = if (maxCoord > 1.5f) IMG_SIZE.toFloat() else 1f
            val x1 = (row[0] / scale).coerceIn(0f, 1f)
            val y1 = (row[1] / scale).coerceIn(0f, 1f)
            val x2 = (row[2] / scale).coerceIn(0f, 1f)
            val y2 = (row[3] / scale).coerceIn(0f, 1f)
            if (x2 <= x1 || y2 <= y1) continue
            val areaFrac = (x2 - x1) * (y2 - y1)
            if (areaFrac < MIN_AREA_FRAC) continue
            val midX = ((x1 + x2) / 2f).coerceIn(0f, 1f)
            val zone = when {
                midX < CENTER_MIN_X -> "left"
                midX > CENTER_MAX_X -> "right"
                else -> "center"
            }
            val label = labels.getOrElse(clsIdx) { "object" }
            candidates.add(Detection(RectF(x1, y1, x2, y2), midX, areaFrac, zone, label, score))
        }
        candidates.sortByDescending { it.conf }
        return candidates.sortedWith(compareBy<Detection> { it.zone != "center" }.thenByDescending { it.areaFrac * it.conf })
    }

    private fun fillNchwBuffer(bitmap: Bitmap) {
        val pixels = IntArray(IMG_SIZE * IMG_SIZE)
        bitmap.getPixels(pixels, 0, IMG_SIZE, 0, 0, IMG_SIZE, IMG_SIZE)
        val planeSize = IMG_SIZE * IMG_SIZE
        val gOffset = planeSize * 4
        val bOffset = planeSize * 8
        for (i in 0 until planeSize) {
            val px = pixels[i]
            inputBuffer.putFloat(i * 4, ((px shr 16) and 0xFF) / 255.0f)
            inputBuffer.putFloat(gOffset + i * 4, ((px shr 8) and 0xFF) / 255.0f)
            inputBuffer.putFloat(bOffset + i * 4, (px and 0xFF) / 255.0f)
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
                if (score > bestScore) { bestScore = score; bestClass = c }
            }
            if (bestScore < CONF_THRESHOLD || bestClass < 0) continue
            val cx = out[0][i]; val cy = out[1][i]; val w = out[2][i]; val h = out[3][i]
            val x1 = max(0f, cx - w / 2f); val y1 = max(0f, cy - h / 2f)
            val x2 = min(1f, cx + w / 2f); val y2 = min(1f, cy + h / 2f)
            val areaFrac = max(0f, x2 - x1) * max(0f, y2 - y1)
            if (areaFrac < MIN_AREA_FRAC) continue
            val midX = ((x1 + x2) / 2f).coerceIn(0f, 1f)
            val zone = when { midX < CENTER_MIN_X -> "left"; midX > CENTER_MAX_X -> "right"; else -> "center" }
            val label = labels.getOrElse(bestClass) { "object" }
            candidates.add(Detection(RectF(x1, y1, x2, y2), midX, areaFrac, zone, label, bestScore))
        }
        candidates.sortByDescending { it.conf }
        val kept = ArrayList<Detection>()
        for (cand in candidates) {
            if (kept.none { iou(it.rectNorm, cand.rectNorm) > IOU_THRESHOLD }) kept.add(cand)
        }
        kept.sortWith(compareBy<Detection> { it.zone != "center" }.thenByDescending { it.areaFrac * it.conf })
        return kept
    }

    private fun iou(a: RectF, b: RectF): Float {
        val inter = max(0f, min(a.right, b.right) - max(a.left, b.left)) * max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
        if (inter <= 0f) return 0f
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        return inter / (areaA + areaB - inter + 1e-6f)
    }

    private fun estimateDistanceFromYolo(dets: List<Detection>): Float? {
        val focus = dets.firstOrNull { it.zone == "center" } ?: dets.firstOrNull() ?: return null
        if (focus.areaFrac < 0.08f) return null
        return (220f / kotlin.math.sqrt(focus.areaFrac.coerceIn(0.08f, 0.9f))).coerceIn(35f, 150f)
    }

    private fun tickProximityBeeps() {
        if (isSpeaking) return
        val now = System.currentTimeMillis()
        val dets = latestDetections
        val focusDet = dets.firstOrNull { it.zone == "center" } ?: dets.firstOrNull()
        val dist = distanceCm ?: estimateDistanceFromYolo(dets) ?: return
        if (dist !in 0f..BEEP_MAX_CM) return

        val tt = ((dist - BEEP_MIN_CM) / (BEEP_MAX_CM - BEEP_MIN_CM)).coerceIn(0f, 1f)
        val interval = BEEP_FAST_MS + (tt * (BEEP_SLOW_MS - BEEP_FAST_MS)).toLong()
        if (now - lastBeepMs >= interval) {
            lastBeepMs = now
            val panX = focusDet?.midX ?: 0.5f
            val freq = when {
                dist < WALL_DIST_CM -> 1560
                dist < URGENT_CM -> 1320
                else -> 880
            }
            val dur = if (dist < URGENT_CM) 85 else 65
            playSpatialTone(freq, dur, panX)
        }
    }

    private fun pushHit(q: ArrayDeque<Boolean>, v: Boolean) {
        q.addLast(v)
        while (q.size > CONFIRM_WINDOW) q.removeFirst()
    }

    private fun evaluateWarningsAndBeeps(detections: List<Detection>) {
        val now = System.currentTimeMillis()
        val tick = SystemClock.elapsedRealtime()
        if (speechPaused && tick - speechPausedAtMs > SPEECH_PAUSE_AUTO_RESUME_MS) resumeSpeech()
        checkBattery(tick)

        val dist = distanceCm
        val lane = if (tick - lastDepthResultMs <= DEPTH_STALE_MS) latestClearLane else ClearLane.CENTER
        val veryClose = dist != null && dist in 0f..STOP_CM
        val closeAhead = dist != null && dist in 0f..URGENT_CM

        val centerDet = detections.firstOrNull { it.zone == "center" }
        val confirmedClose = dist != null && dist < CLOSE_DIST_CM
        val centerValid = centerDet != null && (confirmedClose || centerDet.areaFrac >= CENTER_ALONE_MIN_AREA)

        pushHit(recentCenterHits, centerValid || veryClose || lane == ClearLane.BLOCKED)
        pushHit(recentLeftHits, detections.any { it.zone == "left" && it.areaFrac >= SIDE_MIN_AREA })
        pushHit(recentRightHits, detections.any { it.zone == "right" && it.areaFrac >= SIDE_MIN_AREA })
        val hits = recentCenterHits.count { it }
        val leftObs = recentLeftHits.count { it } >= SIDE_CONFIRM_HITS
        val rightObs = recentRightHits.count { it } >= SIDE_CONFIRM_HITS
        val farAhead = centerDet != null && !centerValid

        val effLane = when {
            lane == ClearLane.LEFT && leftObs -> ClearLane.CENTER
            lane == ClearLane.RIGHT && rightObs -> ClearLane.CENTER
            else -> lane
        }

        val notes = ArrayList<String>()
        when {
            leftObs && rightObs -> notes.add("obstacles on both sides")
            leftObs -> notes.add("obstacle on the left")
            rightObs -> notes.add("obstacle on the right")
        }
        if (farAhead) notes.add("something further ahead")
        val noteText = notes.joinToString(" and ")
        val butNote = if (noteText.isEmpty()) "" else ", though there is $noteText"
        val alsoNote = if (noteText.isEmpty()) "" else ", also $noteText"
        val distPhrase = if (dist != null && dist > 0f) ", ${dist.roundToInt()} centimeters" else ""

        if (currentMode != 1) return
        if (veryClose) return

        if (!connected && tick - lastSensorWarnMs >= SENSOR_WARN_EVERY_MS) {
            lastSensorWarnMs = tick
            speakNow("Range sensor offline. Relying on vision only.")
            return
        }

        if (isSpeaking) return
        val phrase = when {
            closeAhead -> "Obstacle close ahead$distPhrase$alsoNote"
            effLane == ClearLane.LEFT -> "Left looks clearer$distPhrase"
            effLane == ClearLane.RIGHT -> "Right looks clearer$distPhrase"
            effLane == ClearLane.BLOCKED -> "Path looks tight ahead$distPhrase$alsoNote"
            hits >= CONFIRM_HITS && centerDet != null -> "Obstacle ahead$distPhrase$alsoNote"
            !connected -> "Vision shows a clear lane$butNote"
            else -> "Path clear$butNote"
        }

        val key = phrase.filterNot { it.isDigit() }
        val sinceMs = now - lastSpokenMs
        val calm = effLane == ClearLane.CENTER && !closeAhead && hits < CONFIRM_HITS
        if ((key != lastPhrase && sinceMs >= CHANGE_MIN_GAP_MS) || (!calm && sinceMs >= SPEAK_INTERVAL_MS)) {
            lastSpokenMs = now
            lastPhrase = key
            speakNow(phrase)
        }
    }

    private fun isStopWord(raw: String): Boolean = norm(raw).trimEnd('.', '!', '?') in stopExact

    private fun checkWall() {
        val dist = distanceCm
        if (dist == null || dist <= 0f) { stopReadings = 0; return }
        val tick = SystemClock.elapsedRealtime()
        stopReadings = if (dist <= STOP_CM) stopReadings + 1 else 0
        if (stopReadings < 2) return

        if (dist <= WALL_SOUND_CM && tick - lastWallSoundMs >= 3000L) {
            lastWallSoundMs = tick
            vibrateWarning()
            if (playWallSound()) return
        }
        if (currentMode == 1 && tick - lastBlockedSpokenMs >= BLOCKED_REPEAT_MS) {
            lastBlockedSpokenMs = tick
            lastPhrase = "blocked"
            vibrateWarning()
            speakNow("Stop. Path blocked ahead, ${dist.roundToInt()} centimeters.", urgent = true)
        }
    }

    private fun playWallSound(): Boolean {
        val id = resources.getIdentifier("wall_alert", "raw", packageName)
        if (id == 0) return false
        return try {
            if (wallPlayer == null) wallPlayer = MediaPlayer.create(this, id)
            tts?.stop()
            isSpeaking = false
            wallPlayer?.let { it.seekTo(0); it.start() } != null
        } catch (_: Throwable) { false }
    }

    private fun setHudHidden(hidden: Boolean) {
        runOnUiThread {
            hudHidden = hidden
            val v = if (hidden) View.GONE else View.VISIBLE
            hudText.visibility = v
            controlsBar?.visibility = v
            overlayView.showBoxes = !hidden
            overlayView.invalidate()
            speakNow(if (hidden) "HUD hidden. Tap the screen to restore." else "HUD restored.", force = true)
        }
    }

    private fun offlineVoices() = tts?.voices.orEmpty()
        .filter { it.locale.language == "en" && !it.isNetworkConnectionRequired && "notInstalled" !in it.features }
        .sortedBy { it.name }

    private fun nextVoice() {
        val engine = tts ?: return
        val list = try { offlineVoices() } catch (_: Throwable) { emptyList() }
        if (list.size < 2) {
            speakNow("No alternate English voice installed.", force = true)
            return
        }
        val next = list[(list.indexOfFirst { it.name == engine.voice?.name } + 1) % list.size]
        engine.voice = next
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putString("voice_en", next.name).apply()
        speakNow("Voice updated, sir.", force = true)
    }

    private fun changeRate(by: Float) {
        voiceRate = (voiceRate + by).coerceIn(0.75f, 1.6f)
        tts?.setSpeechRate(voiceRate)
        getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putFloat("rate", voiceRate).apply()
        speakNow("Speech rate adjusted.", force = true)
    }

    private val tiltListener = object : SensorEventListener {
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
        override fun onSensorChanged(event: SensorEvent) {
            val x = event.values[0].toDouble()
            val y = event.values[1].toDouble()
            val z = event.values[2].toDouble()
            val downDeg = Math.toDegrees(Math.atan2(z, Math.sqrt(x * x + y * y))).toFloat()
            val now = SystemClock.elapsedRealtime()
            if (downDeg >= TILT_MIN_DEG || currentMode != 1) { flatSinceMs = 0L; return }
            if (flatSinceMs == 0L) flatSinceMs = now
            if (now - flatSinceMs >= 4000L && now - lastTiltSpokenMs >= 30_000L && !isSpeaking) {
                lastTiltSpokenMs = now
                speakNow("Angle the phone slightly downward for floor coverage.")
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
                    val env = 1.0 - (i.toDouble() / numSamples)
                    val wave = sin(2.0 * PI * i * freqHz / sampleRate) * Short.MAX_VALUE * env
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
            } catch (_: Exception) {}
        }
    }

    private fun applyButtonMode(rawMode: Int) {
        if (rawMode == 8) { setHudHidden(!hudHidden); return }
        val mode = when (rawMode) { 1, 4, 7 -> rawMode; else -> 1 }
        handler.removeCallbacks(returnToBaseRunnable)
        currentMode = mode
        if (mode == 1 || mode == 4) baseMode = mode
        modeText = modeLabel(mode)
        lastPhrase = ""
        refreshControls()
        updateHud()
        when (mode) {
            1 -> speakNow("Walk mode active.", force = true)
            4 -> speakNow("Beeps only mode.", force = true)
            7 -> { announceObjectsAhead(); handler.postDelayed(returnToBaseRunnable, RETURN_TO_BASE_MS) }
        }
    }

    private fun updateHud() {
        runOnUiThread {
            val topObj = latestDetections.firstOrNull()
            val detSummary = topObj?.let { "${it.label} (${it.zone}, ${(it.conf * 100).toInt()}%)" } ?: "none"
            hudText.text = buildString {
                append("BLE: $connectionState | Dist: $distanceText | $modeText")
                append("\nDepth $depthModelStatus (${depthInferMs.toInt()} ms): Lane=${latestClearLane.name}")
                append("\nYOLO $modelName (${inferMs.toInt()} ms): $detSummary | $voiceStatusText")
                append("\n$zoomText | Light ${lastLuma.toInt()} ${if (torchOn) "(torch on)" else ""} | ${if (speechPaused) "PAUSED" else "speech on"}")
                if (interpreter == null && lastModelError != null) append("\nErr: $lastModelError")
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startScan() {
        if (!active || scanning || connected) return
        val scanner = btAdapter?.bluetoothLeScanner ?: return
        connectionState = "Scanning..."
        updateHud()
        scanning = true
        scanner.startScan(
            listOf(ScanFilter.Builder().setServiceUuid(ParcelUuid(SERVICE_UUID)).build()),
            ScanSettings.Builder().setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY).build(),
            scanCallback
        )
    }

    @SuppressLint("MissingPermission")
    private fun stopScan() {
        if (!scanning) return
        scanning = false
        try { btAdapter?.bluetoothLeScanner?.stopScan(scanCallback) } catch (_: Exception) {}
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
                connected = true; connectionState = "Discovering..."; updateHud(); g.discoverServices()
            } else {
                connected = false; distanceCm = null; distanceText = "-- cm"; connectionState = "Reconnecting..."; updateHud(); closeGatt(); scheduleReconnect()
            }
        }
        @SuppressLint("MissingPermission")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            val distChar = g.getService(SERVICE_UUID)?.getCharacteristic(DIST_UUID) ?: run {
                connectionState = "Service missing"; updateHud(); closeGatt(); scheduleReconnect(); return
            }
            connectionState = "Connected"; updateHud(); enableNotifications(g, distChar)
        }
        @SuppressLint("MissingPermission")
        override fun onDescriptorWrite(g: BluetoothGatt, descriptor: BluetoothGattDescriptor, status: Int) {
            if (descriptor.characteristic.uuid == DIST_UUID) {
                g.getService(SERVICE_UUID)?.getCharacteristic(BUTTON_UUID)?.let { enableNotifications(g, it) }
            }
        }
        @Deprecated("Deprecated in Java")
        override fun onCharacteristicChanged(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic) {
            val value = characteristic.value ?: return
            handleCharacteristic(characteristic.uuid, value)
        }
        override fun onCharacteristicChanged(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic, value: ByteArray) =
            handleCharacteristic(characteristic.uuid, value)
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
            DIST_UUID -> if (bytes.size >= 3) {
                val raw = (bytes[0].toInt() and 0xFF) or ((bytes[1].toInt() and 0xFF) shl 8)
                val sensorOk = (bytes[2].toInt() and 0xFF) == 1
                if (!sensorOk || raw == 0xFFFF) { distanceCm = null; distanceText = "No reading" }
                else { val cm = raw / 10.0f; distanceCm = cm; distanceText = String.format(Locale.US, "%.1f cm", cm) }
                updateHud()
                runOnUiThread { checkWall() }
            }
            BUTTON_UUID -> if (bytes.isNotEmpty()) {
                val mode = bytes[0].toInt() and 0xFF
                runOnUiThread { applyButtonMode(mode) }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun closeGatt() { try { gatt?.disconnect(); gatt?.close() } catch (_: Exception) {}; gatt = null }

    private fun scheduleReconnect() {
        if (!active) return
        handler.removeCallbacks(reconnectRunnable)
        handler.postDelayed(reconnectRunnable, 2000L)
    }
}

class DetectionOverlayView(context: Context) : View(context) {
    private var detections: List<Detection> = emptyList()
    var showBoxes = true
    private val boxPaint = Paint().apply { color = Color.GREEN; style = Paint.Style.STROKE; strokeWidth = 5f }
    private val textBgPaint = Paint().apply { color = 0xCC000000.toInt(); style = Paint.Style.FILL }
    private val textPaint = Paint().apply { color = Color.WHITE; textSize = 36f; isAntiAlias = true }
    fun updateDetections(newDetections: List<Detection>) { detections = newDetections; postInvalidate() }
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat(); val h = height.toFloat()
        if (w <= 0f || h <= 0f || !showBoxes) return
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