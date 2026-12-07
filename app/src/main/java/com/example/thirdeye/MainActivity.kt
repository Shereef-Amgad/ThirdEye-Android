package com.example.thirdeye

import android.Manifest
import android.annotation.SuppressLint
import android.bluetooth.*
import android.bluetooth.le.ScanCallback
import android.bluetooth.le.ScanFilter
import android.bluetooth.le.ScanResult
import android.bluetooth.le.ScanSettings
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.ParcelUuid
import android.view.Gravity
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import java.util.UUID

class MainActivity : AppCompatActivity() {

    companion object {
        val SERVICE_UUID: UUID = UUID.fromString("6e400001-b5a3-f393-e0a9-e50e24dcca9e")
        val DIST_UUID: UUID    = UUID.fromString("6e400002-b5a3-f393-e0a9-e50e24dcca9e")
        val BUTTON_UUID: UUID  = UUID.fromString("6e400003-b5a3-f393-e0a9-e50e24dcca9e")
        val CCCD_UUID: UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")
    }

    private lateinit var statusView: TextView
    private val handler = Handler(Looper.getMainLooper())

    private var btAdapter: BluetoothAdapter? = null
    private var gatt: BluetoothGatt? = null
    private var scanning = false
    private var connected = false
    private var active = false

    private var connectionState = "Waiting for permissions..."
    private var distanceText = "-- cm"
    private var modeText = "Mode 1"

    private val neededPermissions: Array<String>
        get() {
            val list = mutableListOf(Manifest.permission.CAMERA)
            if (Build.VERSION.SDK_INT >= 31) {
                list += Manifest.permission.BLUETOOTH_SCAN
                list += Manifest.permission.BLUETOOTH_CONNECT
            } else {
                list += Manifest.permission.ACCESS_FINE_LOCATION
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
        statusView = TextView(this).apply {
            textSize = 24f
            gravity = Gravity.CENTER
            setPadding(32, 32, 32, 32)
        }
        setContentView(statusView)

        val manager = getSystemService(BLUETOOTH_SERVICE) as BluetoothManager
        btAdapter = manager.adapter
        permissionLauncher.launch(neededPermissions)
    }

    override fun onResume() {
        super.onResume()
        checkAndStart()
    }

    override fun onDestroy() {
        active = false
        stopScan()
        closeGatt()
        super.onDestroy()
    }

    private fun hasPermissions(): Boolean = neededPermissions.all {
        ContextCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED
    }

    private fun checkAndStart() {
        if (!hasPermissions()) {
            connectionState = "Missing permissions.\nGrant them in Settings -> Apps -> ThirdEye."
            updateUi()
            return
        }
        val adapter = btAdapter
        if (adapter == null || !adapter.isEnabled) {
            connectionState = "Bluetooth is OFF.\nTurn it on to connect."
            updateUi()
            return
        }
        if (!active) {
            active = true
            startScan()
        }
    }

    private fun updateUi() {
        runOnUiThread {
            statusView.text = buildString {
                appendLine("ThirdEye BLE")
                appendLine()
                appendLine("Status: $connectionState")
                appendLine("Distance: $distanceText")
                appendLine("ESP32: $modeText")
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startScan() {
        if (!active || scanning || connected) return
        val scanner = btAdapter?.bluetoothLeScanner ?: return

        connectionState = "Scanning for ThirdEye..."
        updateUi()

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
            connectionState = "Found ThirdEye, connecting..."
            updateUi()
            gatt = result.device.connectGatt(this@MainActivity, false, gattCallback, BluetoothDevice.TRANSPORT_LE)
        }

        override fun onScanFailed(errorCode: Int) {
            scanning = false
            connectionState = "Scan failed ($errorCode), retrying..."
            updateUi()
            scheduleReconnect()
        }
    }

    private val gattCallback = object : BluetoothGattCallback() {
        @SuppressLint("MissingPermission")
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            if (newState == BluetoothProfile.STATE_CONNECTED && status == BluetoothGatt.GATT_SUCCESS) {
                connected = true
                connectionState = "Connected, discovering services..."
                updateUi()
                g.discoverServices()
            } else {
                connected = false
                distanceText = "-- cm"
                connectionState = "Disconnected, reconnecting..."
                updateUi()
                closeGatt()
                scheduleReconnect()
            }
        }

        @SuppressLint("MissingPermission")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            val service = g.getService(SERVICE_UUID)
            val distChar = service?.getCharacteristic(DIST_UUID)
            if (distChar == null) {
                connectionState = "ThirdEye service not found"
                updateUi()
                closeGatt()
                scheduleReconnect()
                return
            }
            connectionState = "Connected"
            updateUi()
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
                    distanceText = if (!sensorOk || raw == 0xFFFF) {
                        "No reading"
                    } else {
                        String.format("%.1f cm", raw / 10.0f)
                    }
                    updateUi()
                }
            }
            BUTTON_UUID -> {
                if (bytes.isNotEmpty()) {
                    val mode = bytes[0].toInt() and 0xFF
                    modeText = "Mode $mode"
                    updateUi()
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
package com.example.thirdeye

import android.Manifest
import android.bluetooth.BluetoothManager
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {
    private lateinit var status: TextView

    private val needed: Array<String>
        get() {
            val list = mutableListOf(Manifest.permission.CAMERA)
            if (Build.VERSION.SDK_INT >= 31) {
                list += Manifest.permission.BLUETOOTH_SCAN
                list += Manifest.permission.BLUETOOTH_CONNECT
            } else {
                list += Manifest.permission.ACCESS_FINE_LOCATION
            }
            if (Build.VERSION.SDK_INT >= 33) {
                list += Manifest.permission.POST_NOTIFICATIONS
            }
            return list.toTypedArray()
        }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
            refresh()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        status = TextView(this).apply {
            textSize = 22f
            gravity = Gravity.CENTER
            setPadding(32, 32, 32, 32)
        }
        setContentView(status)
        permissionLauncher.launch(needed)
    }

    override fun onResume() {
        super.onResume()
        refresh()
    }

    private fun refresh() {
        val missing = needed.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        val btAdapter = (getSystemService(BLUETOOTH_SERVICE) as BluetoothManager).adapter
        status.text = when {
            missing.isNotEmpty() ->
                "Missing permissions:\n" + missing.joinToString("\n") { it.substringAfterLast('.') } +
                    "\n\nGrant them in Settings → Apps → ThirdEye → Permissions."
            btAdapter == null || !btAdapter.isEnabled ->
                "Turn Bluetooth on, then reopen the app."
            else ->
                "ThirdEye ready.\nAll permissions granted."
        }
    }
}
