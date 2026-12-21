package com.vitalguard.tester

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import org.json.JSONArray
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var etServerUrl: EditText
    private lateinit var etDeviceId: EditText
    private lateinit var tvGpsCoords: TextView
    private lateinit var btnTestHealth: Button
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
        btnTestHealth = findViewById(R.id.btnTestHealth)
        btnSendOnce = findViewById(R.id.btnSendOnce)
        swAutoSend = findViewById(R.id.swAutoSend)
        cardResult = findViewById(R.id.cardResult)
        tvStatusBadge = findViewById(R.id.tvStatusBadge)
        tvResultDetails = findViewById(R.id.tvResultDetails)

        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        requestLocationUpdates()

        btnTestHealth.setOnClickListener { testCloudHealth() }
        btnSendOnce.setOnClickListener { sendCurrentLocation() }
        swAutoSend.setOnCheckedChangeListener { _, isChecked ->
            if (isChecked) {
                handler.post(autoRunnable)
            } else {
                handler.removeCallbacks(autoRunnable)
            }
        }
    }

    private fun hasLocationPermission(): Boolean {
        val fine = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val coarse = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        return fine || coarse
    }

    private fun isPhoneLocationEnabled(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            locationManager.isLocationEnabled
        } else {
            locationManager.isProviderEnabled(LocationManager.GPS_PROVIDER) ||
                locationManager.isProviderEnabled(LocationManager.NETWORK_PROVIDER)
        }
    }

    private fun pickBestLastKnownLocation(): Location? {
        if (!hasLocationPermission()) return null
        var best: Location? = null
        val providers = locationManager.getProviders(true)
        for (provider in providers) {
            try {
                val loc = locationManager.getLastKnownLocation(provider) ?: continue
                if (best == null || loc.time > best.time) {
                    best = loc
                }
            } catch (_: SecurityException) {
            }
        }
        return best
    }

    private fun requestLocationUpdates() {
        if (!hasLocationPermission()) {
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

        if (!isPhoneLocationEnabled()) {
            tvGpsCoords.text = "GPS: Phone Location is OFF! Turn ON Location."
            return
        }

        val providers = locationManager.getProviders(true)
        for (provider in providers) {
            if (provider == LocationManager.PASSIVE_PROVIDER) continue
            try {
                locationManager.requestLocationUpdates(provider, 2000L, 1f, locationListener)
            } catch (_: Exception) {
            }
        }

        pickBestLastKnownLocation()?.let { updateCoords(it) }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 1001 && grantResults.any { it == PackageManager.PERMISSION_GRANTED }) {
            requestLocationUpdates()
        }
    }

    private fun updateCoords(loc: Location) {
        lastLat = loc.latitude
        lastLng = loc.longitude
        tvGpsCoords.text = "GPS (${loc.provider}): %.6f, %.6f (±%.0fm)".format(loc.latitude, loc.longitude, loc.accuracy)
    }

    private fun setCardState(bgHex: String, titleHex: String, title: String, details: String) {
        cardResult.setBackgroundColor(Color.parseColor(bgHex))
        tvStatusBadge.setTextColor(Color.parseColor(titleHex))
        tvStatusBadge.text = title
        tvResultDetails.text = details
    }

    private fun testCloudHealth() {
        val baseUrl = etServerUrl.text.toString().trim().trimEnd('/')
        setCardState("#E0F2FE", "#0369A1", "CONNECTING...", "Checking $baseUrl/gradio_api/jcsti/health")

        thread {
            try {
                val conn = (URL("$baseUrl/gradio_api/jcsti/health").openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = 25000
                    readTimeout = 25000
                }
                val code = conn.responseCode
                val body = (if (code in 200..299) conn.inputStream else conn.errorStream)
                    ?.bufferedReader()?.readText().orEmpty()

                if (code in 200..299 && body.trim().startsWith("{")) {
                    val json = JSONObject(body)
                    val zones = json.optInt("zones_loaded", 0)
                    val svc = json.optString("service", "JCSTI")
                    runOnUiThread {
                        setCardState(
                            "#DCFCE7", "#15803D",
                            "CLOUD CONNECTED!",
                            "Service: $svc\nZones Loaded: $zones\nURL: $baseUrl"
                        )
                    }
                } else {
                    runOnUiThread {
                        setCardState("#FEE2E2", "#B91C1C", "HTTP $code", body.take(250))
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setCardState("#FEE2E2", "#B91C1C", "CONNECTION FAILED", "Error: ${e.message}")
                }
            }
        }
    }

    private fun httpPostJson(urlStr: String, body: JSONObject): Pair<Int, String> {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            setRequestProperty("Content-Type", "application/json")
            connectTimeout = 25000
            readTimeout = 25000
            doOutput = true
        }
        OutputStreamWriter(conn.outputStream).use { it.write(body.toString()) }
        val code = conn.responseCode
        val text = (if (code in 200..299) conn.inputStream else conn.errorStream)
            ?.bufferedReader()?.readText().orEmpty()
        return Pair(code, text)
    }

    private fun callGradio6Telemetry(baseUrl: String, deviceId: String, lat: Double, lng: Double): JSONObject {
        val gradioPayload = JSONObject().apply {
            put("data", JSONArray().apply {
                put(deviceId)
                put(lat)
                put(lng)
                put(1850)
                put(0)
            })
        }
        val (postCode, postBody) = httpPostJson("$baseUrl/gradio_api/call/telemetry_json", gradioPayload)
        if (postCode !in 200..299) {
            throw RuntimeException("HTTP $postCode: $postBody")
        }
        val eventId = JSONObject(postBody).getString("event_id")

        val getConn = (URL("$baseUrl/gradio_api/call/telemetry_json/$eventId").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 25000
            readTimeout = 25000
        }
        val sseText = getConn.inputStream.bufferedReader().readText()
        val dataLine = sseText.lines().lastOrNull { it.startsWith("data:") }
            ?: throw RuntimeException("Unexpected Gradio response: $sseText")
        val arr = JSONArray(dataLine.removePrefix("data:").trim())
        return arr.getJSONObject(0)
    }

    private fun sendCurrentLocation() {
        if (!hasLocationPermission()) {
            requestLocationUpdates()
            setCardState("#FEF3C7", "#B45309", "PERMISSION NEEDED", "Please grant Location permission and tap again.")
            return
        }

        if (!isPhoneLocationEnabled()) {
            setCardState("#FEE2E2", "#B91C1C", "LOCATION IS OFF", "Turn ON Location/GPS on your phone.")
            startActivity(Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS))
            return
        }

        // Refresh from all available providers (fused, network, gps, passive)
        if (lastLat == null || lastLng == null) {
            pickBestLastKnownLocation()?.let { updateCoords(it) }
        }

        val lat = lastLat
        val lng = lastLng
        if (lat == null || lng == null) {
            requestLocationUpdates()
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                val providers = locationManager.getProviders(true)
                val targetProvider = when {
                    providers.contains("fused") -> "fused"
                    providers.contains(LocationManager.NETWORK_PROVIDER) -> LocationManager.NETWORK_PROVIDER
                    providers.contains(LocationManager.GPS_PROVIDER) -> LocationManager.GPS_PROVIDER
                    else -> null
                }
                if (targetProvider != null) {
                    setCardState("#E0F2FE", "#0369A1", "FETCHING GPS...", "Getting live fix from $targetProvider...")
                    try {
                        locationManager.getCurrentLocation(targetProvider, null, mainExecutor) { loc ->
                            if (loc != null) {
                                updateCoords(loc)
                                sendCoordsToCloud(loc.latitude, loc.longitude)
                            } else {
                                setCardState("#FEF3C7", "#B45309", "NO GPS FIX YET", "Open Google Maps once to warm up GPS, then tap again.")
                            }
                        }
                        return
                    } catch (_: SecurityException) {
                    }
                }
            }
            setCardState("#FEF3C7", "#B45309", "WAITING FOR GPS", "Open Google Maps once or step near a window, then tap again.")
            return
        }

        sendCoordsToCloud(lat, lng)
    }

    private fun sendCoordsToCloud(lat: Double, lng: Double) {
        val baseUrl = etServerUrl.text.toString().trim().trimEnd('/')
        val deviceId = etDeviceId.text.toString().trim().ifEmpty { "VG_001" }

        setCardState("#E0F2FE", "#0369A1", "SENDING GPS...", "Lat: %.6f, Lng: %.6f\nWaiting for Cloud ML...".format(lat, lng))

        thread {
            try {
                val directBody = JSONObject().apply {
                    put("device_id", deviceId)
                    put("lat", lat)
                    put("lng", lng)
                    put("gsr", 1850)
                    put("fall_flag", 0)
                }

                var (code, resp) = httpPostJson("$baseUrl/gradio_api/jcsti/telemetry", directBody)
                val json: JSONObject = if (code in 200..299 && resp.trim().startsWith("{")) {
                    JSONObject(resp)
                } else {
                    callGradio6Telemetry(baseUrl, deviceId, lat, lng)
                }

                val status = json.optString("status", "UNKNOWN")
                val zone = json.optString("zone", "UNKNOWN")
                val matchType = json.optString("match_type", "")
                val area = json.optString("area", "Unknown")
                val category = json.optString("area_category", "")
                val risk = json.optDouble("risk_score", 0.0)
                val buzzer = json.optInt("buzzer", 0)
                val schedMismatch = json.optBoolean("schedule_mismatch", false)
                val weather = json.optString("weather", "Clear")
                val isDark = json.optBoolean("is_dark", false)
                val speedKmh = json.optDouble("speed_kmh", 0.0)
                val dwellSec = json.optInt("dwell_sec", 0)
                val anomaly = json.optBoolean("anomaly_detected", false)

                val reasonsArr = json.optJSONArray("risk_reasons")
                val reasonsSb = StringBuilder()
                if (reasonsArr != null && reasonsArr.length() > 0) {
                    reasonsSb.append("\n\nWhy this Zone/Status:")
                    for (i in 0 until reasonsArr.length()) {
                        reasonsSb.append("\n• ").append(reasonsArr.getString(i))
                    }
                } else {
                    val zr = json.optString("zone_reason", "")
                    if (zr.isNotEmpty()) reasonsSb.append("\n\nWhy: ").append(zr)
                }

                fun fmtZone(key: String, label: String): String {
                    val obj = json.optJSONObject(key) ?: return ""
                    val name = obj.optString("name", "")
                    val dist = obj.optDouble("distance_m", -1.0)
                    if (name.isEmpty() || dist < 0) return ""
                    val distStr = if (dist >= 1000.0) "%.2f km".format(dist / 1000.0) else "${dist.toInt()} m"
                    return "\n$label: $name ($distStr)"
                }

                val nearbyInfo = "\n\n--- Nearby Zones ---" +
                    fmtZone("nearest_green", "Nearest Green") +
                    fmtZone("nearest_yellow", "Nearest Yellow")

                runOnUiThread {
                    val modeTag = if (matchType.isNotEmpty()) " [$matchType]" else ""
                    val lightTag = if (isDark) "Dark/Night" else "Daylight"
                    val anomTag = if (anomaly) " | ANOMALY!" else ""
                    val details =
                        "Area: $area ($category)$modeTag\nContext: $weather ($lightTag) | Speed: $speedKmh km/h | Dwell: ${dwellSec}s$anomTag\nSmooth Risk: $risk | Schedule Mismatch: $schedMismatch | Buzzer: ${if (buzzer == 1) "ON" else "OFF"}$reasonsSb$nearbyInfo"
                    when (status) {
                        "UNSAFE" -> setCardState("#FEE2E2", "#B91C1C", "CONNECTED | $status ($zone)", details)
                        "CAUTION" -> setCardState("#FEF3C7", "#B45309", "CONNECTED | $status ($zone)", details)
                        else -> setCardState("#DCFCE7", "#15803D", "CONNECTED | $status ($zone)", details)
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    setCardState("#FEE2E2", "#B91C1C", "CONNECTION ERROR", "Failed: ${e.message}")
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
