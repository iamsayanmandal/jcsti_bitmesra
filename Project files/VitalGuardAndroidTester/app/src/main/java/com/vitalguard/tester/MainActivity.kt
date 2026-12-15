package com.vitalguard.tester

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var etServerUrl: EditText
    private lateinit var etDeviceId: EditText
    private lateinit var tvGpsCoords: TextView
    private lateinit var btnSendOnce: Button
    private lateinit var swAutoSend: Switch
    private lateinit var cardResult: LinearLayout
    private lateinit var tvStatusBadge: TextView
    private lateinit var tvResultDetails: TextView

    private lateinit var locationManager: LocationManager
    private var lastLat: Double? = null
    private var lastLng: Double? = null

    private val handler = Handler(Looper.getMainLooper())
    private val autoRunnable = object : Runnable {
        override fun run() {
            if (swAutoSend.isChecked) {
                sendCurrentLocation()
                handler.postDelayed(this, 5000)
            }
        }
    }

    private val locationListener = LocationListener { loc ->
        updateCoords(loc)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        etServerUrl = findViewById(R.id.etServerUrl)
        etDeviceId = findViewById(R.id.etDeviceId)
        tvGpsCoords = findViewById(R.id.tvGpsCoords)
        btnSendOnce = findViewById(R.id.btnSendOnce)
        swAutoSend = findViewById(R.id.swAutoSend)
        cardResult = findViewById(R.id.cardResult)
        tvStatusBadge = findViewById(R.id.tvStatusBadge)
        tvResultDetails = findViewById(R.id.tvResultDetails)

        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        requestLocationUpdates()

        btnSendOnce.setOnClickListener { sendCurrentLocation() }
        swAutoSend.setOnCheckedChangeListener { _, isChecked ->
            if (isChecked) {
                handler.post(autoRunnable)
            } else {
                handler.removeCallbacks(autoRunnable)
            }
        }
    }

    private fun requestLocationUpdates() {
        val fineGranted = ActivityCompat.checkSelfPermission(
            this, Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED

        if (!fineGranted) {
            ActivityCompat.requestPermissions(
                this,
                arrayOf(
                    Manifest.permission.ACCESS_FINE_LOCATION,
                    Manifest.permission.ACCESS_COARSE_LOCATION
                ),
                1001
            )
            return
        }

        if (locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER)) {
            locationManager.requestLocationUpdates(LocationManager.GPS_PROVIDER, 2000L, 1f, locationListener)
            locationManager.getLastKnownLocation(LocationManager.GPS_PROVIDER)?.let { updateCoords(it) }
        }
        if (locationManager.isProviderEnabled(LocationManager.NETWORK_PROVIDER)) {
            locationManager.requestLocationUpdates(LocationManager.NETWORK_PROVIDER, 2000L, 1f, locationListener)
            if (lastLat == null) {
                locationManager.getLastKnownLocation(LocationManager.NETWORK_PROVIDER)?.let { updateCoords(it) }
            }
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 1001 && grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            requestLocationUpdates()
        }
    }

    private fun updateCoords(loc: Location) {
        lastLat = loc.latitude
        lastLng = loc.longitude
        tvGpsCoords.text = "GPS: %.6f, %.6f (±%.0fm)".format(loc.latitude, loc.longitude, loc.accuracy)
    }

    private fun sendCurrentLocation() {
        val lat = lastLat
        val lng = lastLng
        if (lat == null || lng == null) {
            requestLocationUpdates()
            tvResultDetails.text = "Waiting for GPS fix... Step near a window or turn on Location."
            return
        }

        val baseUrl = etServerUrl.text.toString().trim().trimEnd('/')
        val deviceId = etDeviceId.text.toString().trim().ifEmpty { "VG_001" }

        thread {
            try {
                val url = URL("$baseUrl/telemetry")
                val conn = (url.openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    setRequestProperty("Content-Type", "application/json")
                    connectTimeout = 10000
                    readTimeout = 10000
                    doOutput = true
                }

                val body = JSONObject().apply {
                    put("device_id", deviceId)
                    put("lat", lat)
                    put("lng", lng)
                    put("gsr", 1850)
                    put("fall_flag", 0)
                }

                OutputStreamWriter(conn.outputStream).use { it.write(body.toString()) }
                val code = conn.responseCode
                val responseText = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.readText().orEmpty()

                val json = JSONObject(responseText)
                val status = json.optString("status", "UNKNOWN")
                val zone = json.optString("zone", "UNKNOWN")
                val area = json.optString("area", "Unknown")
                val category = json.optString("area_category", "")
                val risk = json.optDouble("risk_score", 0.0)
                val buzzer = json.optInt("buzzer", 0)
                val schedMismatch = json.optBoolean("schedule_mismatch", false)

                runOnUiThread {
                    tvStatusBadge.text = "STATUS: $status ($zone)"
                    tvResultDetails.text =
                        "Area: $area ($category)\nRisk Score: $risk\nSchedule Mismatch: $schedMismatch\nBuzzer: ${if (buzzer == 1) "ON" else "OFF"}"

                    when (status) {
                        "UNSAFE" -> {
                            cardResult.setBackgroundColor(Color.parseColor("#FEE2E2"))
                            tvStatusBadge.setTextColor(Color.parseColor("#B91C1C"))
                        }
                        "CAUTION" -> {
                            cardResult.setBackgroundColor(Color.parseColor("#FEF3C7"))
                            tvStatusBadge.setTextColor(Color.parseColor("#B45309"))
                        }
                        else -> {
                            cardResult.setBackgroundColor(Color.parseColor("#DCFCE7"))
                            tvStatusBadge.setTextColor(Color.parseColor("#15803D"))
                        }
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvStatusBadge.text = "ERROR"
                    tvResultDetails.text = "Failed: ${e.message}"
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        handler.removeCallbacks(autoRunnable)
        locationManager.removeUpdates(locationListener)
    }
}
