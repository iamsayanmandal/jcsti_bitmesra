package com.vitalguard.tester

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.graphics.Color
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Switch
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL
import kotlin.concurrent.thread

class MainActivity : AppCompatActivity() {

    private lateinit var etServerUrl: EditText
    private lateinit var etDeviceId: EditText
    private lateinit var tvGpsCoords: TextView
    private lateinit var btnTestHealth: Button
    private lateinit var btnSendOnce: Button
    private lateinit var btnSosPanic: Button
    private lateinit var btnNavGreen: Button
    private lateinit var swAutoSend: Switch
    private lateinit var cardResult: LinearLayout
    private lateinit var tvStatusBadge: TextView
    private lateinit var tvResultDetails: TextView

    private lateinit var locationManager: LocationManager
    private var lastLat: Double? = null
    private var lastLng: Double? = null
    private var nearestGreenLat: Double? = null
    private var nearestGreenLng: Double? = null
    private var nearestGreenName: String? = null

    private val locationListener = LocationListener { loc ->
        updateCoords(loc)
    }

    private val serviceReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent == null) return
            val jsonStr = intent.getStringExtra(LocationTrackingService.EXTRA_JSON) ?: return
            val lat = intent.getDoubleExtra(LocationTrackingService.EXTRA_LAT, 0.0)
            val lng = intent.getDoubleExtra(LocationTrackingService.EXTRA_LNG, 0.0)
            val prov = intent.getStringExtra(LocationTrackingService.EXTRA_PROVIDER) ?: "gps"
            val acc = intent.getFloatExtra(LocationTrackingService.EXTRA_ACC, 0f)
            if (lat != 0.0 && lng != 0.0) {
                lastLat = lat
                lastLng = lng
                tvGpsCoords.text = "GPS ($prov): %.6f, %.6f (±%.0fm)".format(lat, lng, acc)
            }
            try {
                renderCloudResponse(JSONObject(jsonStr), vibrateOnUnsafe = false)
            } catch (_: Exception) {
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        etServerUrl = findViewById(R.id.etServerUrl)
        etDeviceId = findViewById(R.id.etDeviceId)
        tvGpsCoords = findViewById(R.id.tvGpsCoords)
        btnTestHealth = findViewById(R.id.btnTestHealth)
        btnSendOnce = findViewById(R.id.btnSendOnce)
        btnSosPanic = findViewById(R.id.btnSosPanic)
        btnNavGreen = findViewById(R.id.btnNavGreen)
        swAutoSend = findViewById(R.id.swAutoSend)
        cardResult = findViewById(R.id.cardResult)
        tvStatusBadge = findViewById(R.id.tvStatusBadge)
        tvResultDetails = findViewById(R.id.tvResultDetails)

        etDeviceId.setText(TelemetryClient.getDefaultDeviceId())

        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        requestPermissionsAndGps()

        btnTestHealth.setOnClickListener { testCloudHealth() }
        btnSendOnce.setOnClickListener { sendCurrentLocation(fallFlag = 0) }
        btnSosPanic.setOnClickListener { sendCurrentLocation(fallFlag = 1) }

        btnNavGreen.setOnClickListener {
            val gLat = nearestGreenLat
            val gLng = nearestGreenLng
            val label = Uri.encode(nearestGreenName ?: "Nearest Safe Zone")
            if (gLat != null && gLng != null) {
                val uri = Uri.parse("google.navigation:q=$gLat,$gLng&mode=w")
                val mapIntent = Intent(Intent.ACTION_VIEW, uri).apply {
                    setPackage("com.google.android.apps.maps")
                }
                if (mapIntent.resolveActivity(packageManager) != null) {
                    startActivity(mapIntent)
                } else {
                    startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("geo:$gLat,$gLng?q=$gLat,$gLng($label)")))
                }
            }
        }

        swAutoSend.setOnCheckedChangeListener { _, isChecked ->
            val svcIntent = Intent(this, LocationTrackingService::class.java).apply {
                putExtra(LocationTrackingService.EXTRA_SERVER_URL, etServerUrl.text.toString().trim())
                putExtra(
                    LocationTrackingService.EXTRA_DEVICE_ID,
                    etDeviceId.text.toString().trim().ifEmpty { TelemetryClient.getDefaultDeviceId() }
                )
            }
            if (isChecked) {
                if (!hasLocationPermission()) {
                    requestPermissionsAndGps()
                    swAutoSend.isChecked = false
                    return@setOnCheckedChangeListener
                }
                ContextCompat.startForegroundService(this, svcIntent)
            } else {
                stopService(svcIntent)
            }
        }
    }

    override fun onStart() {
        super.onStart()
        val filter = IntentFilter(LocationTrackingService.ACTION_UPDATE)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            registerReceiver(serviceReceiver, filter, RECEIVER_NOT_EXPORTED)
        } else {
            registerReceiver(serviceReceiver, filter)
        }
    }

    override fun onStop() {
        try {
            unregisterReceiver(serviceReceiver)
        } catch (_: Exception) {
        }
        super.onStop()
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
        for (provider in locationManager.getProviders(true)) {
            try {
                val loc = locationManager.getLastKnownLocation(provider) ?: continue
                if (best == null || loc.time > best.time) best = loc
            } catch (_: SecurityException) {
            }
        }
        return best
    }

    private fun requestPermissionsAndGps() {
        val needed = mutableListOf<String>()
        if (!hasLocationPermission()) {
            needed.add(Manifest.permission.ACCESS_FINE_LOCATION)
            needed.add(Manifest.permission.ACCESS_COARSE_LOCATION)
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
            ActivityCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            needed.add(Manifest.permission.POST_NOTIFICATIONS)
        }
        if (needed.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 1001)
            return
        }

        if (!isPhoneLocationEnabled()) {
            tvGpsCoords.text = "GPS: Phone Location is OFF! Turn ON Location."
            return
        }

        for (provider in locationManager.getProviders(true)) {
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
        if (requestCode == 1001 && hasLocationPermission()) {
            requestPermissionsAndGps()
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
                    val campusZones = json.optInt("campus_zones_loaded", 0)
                    val svc = json.optString("service", "JCSTI")
                    val fsOk = json.optBoolean("firebase_connected", false)
                    runOnUiThread {
                        setCardState(
                            "#DCFCE7", "#15803D",
                            "CLOUD CONNECTED!",
                            "Service: $svc\nRanchi Zones: $zones | Campus Micro-Zones: $campusZones\nFirestore Enabled: $fsOk\nURL: $baseUrl"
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

    private fun sendCurrentLocation(fallFlag: Int) {
        if (!hasLocationPermission()) {
            requestPermissionsAndGps()
            setCardState("#FEF3C7", "#B45309", "PERMISSION NEEDED", "Please grant Location permission and tap again.")
            return
        }

        if (!isPhoneLocationEnabled()) {
            setCardState("#FEE2E2", "#B91C1C", "LOCATION IS OFF", "Turn ON Location/GPS on your phone.")
            startActivity(Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS))
            return
        }

        if (lastLat == null || lastLng == null) {
            pickBestLastKnownLocation()?.let { updateCoords(it) }
        }

        val lat = lastLat
        val lng = lastLng
        if (lat == null || lng == null) {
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
                                sendCoordsToCloud(loc.latitude, loc.longitude, fallFlag)
                            } else {
                                setCardState("#FEF3C7", "#B45309", "NO GPS FIX YET", "Step near a window or wait 3 seconds, then tap again.")
                            }
                        }
                        return
                    } catch (_: SecurityException) {
                    }
                }
            }
            if (fallFlag == 1) {
                sendCoordsToCloud(23.4123, 85.4399, 1)
            } else {
                setCardState("#FEF3C7", "#B45309", "WAITING FOR GPS", "Open Google Maps once or step near a window, then tap again.")
            }
            return
        }

        sendCoordsToCloud(lat, lng, fallFlag)
    }

    private fun sendCoordsToCloud(lat: Double, lng: Double, fallFlag: Int) {
        val baseUrl = etServerUrl.text.toString().trim().trimEnd('/')
        val deviceId = etDeviceId.text.toString().trim().ifEmpty { TelemetryClient.getDefaultDeviceId() }
        val banner = if (fallFlag == 1) "SENDING SOS EMERGENCY..." else "SENDING GPS..."

        setCardState("#E0F2FE", "#0369A1", banner, "Lat: %.6f, Lng: %.6f\nWaiting for Cloud ML & Firestore...".format(lat, lng))

        thread {
            try {
                val json = TelemetryClient.sendTelemetry(baseUrl, deviceId, lat, lng, fallFlag)
                runOnUiThread { renderCloudResponse(json, vibrateOnUnsafe = true) }
            } catch (e: Exception) {
                runOnUiThread {
                    setCardState("#FEE2E2", "#B91C1C", "CONNECTION ERROR", "Failed: ${e.message}")
                }
            }
        }
    }

    private fun renderCloudResponse(json: JSONObject, vibrateOnUnsafe: Boolean) {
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
        val fsSynced = json.optBoolean("firestore_synced", false)

        val reasonsArr = json.optJSONArray("risk_reasons")
        val reasonsSb = StringBuilder()
        if (reasonsArr != null && reasonsArr.length() > 0) {
            reasonsSb.append("\n\nWhy this Zone/Status:")
            for (i in 0 until reasonsArr.length()) {
                reasonsSb.append("\n• ").append(reasonsArr.getString(i))
            }
        }

        val greenObj = json.optJSONObject("nearest_green")
        if (greenObj != null && greenObj.has("lat") && greenObj.has("lng")) {
            nearestGreenLat = greenObj.optDouble("lat")
            nearestGreenLng = greenObj.optDouble("lng")
            nearestGreenName = greenObj.optString("name", "Nearest Safe Zone")
            val dist = greenObj.optDouble("distance_m", 0.0)
            btnNavGreen.isEnabled = true
            btnNavGreen.text = "Navigate to ${nearestGreenName} (${dist.toInt()} m)"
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

        val modeTag = if (matchType.isNotEmpty()) " [$matchType]" else ""
        val lightTag = if (isDark) "Dark/Night" else "Daylight"
        val anomTag = if (anomaly) " | ANOMALY!" else ""
        val details =
            "Area: $area ($category)$modeTag\n" +
                "Context: $weather ($lightTag) | Speed: $speedKmh km/h | Dwell: ${dwellSec}s$anomTag\n" +
                "Smooth Risk: $risk | Schedule Mismatch: $schedMismatch | Buzzer: ${if (buzzer == 1) "ON" else "OFF"} | Firestore: ${if (fsSynced) "Synced" else "Local"}" +
                "$reasonsSb$nearbyInfo"

        when (status) {
            "UNSAFE" -> {
                if (vibrateOnUnsafe) TelemetryClient.triggerUnsafeVibration(this)
                setCardState("#FEE2E2", "#B91C1C", "CONNECTED | $status ($zone)", details)
            }
            "CAUTION" -> setCardState("#FEF3C7", "#B45309", "CONNECTED | $status ($zone)", details)
            else -> setCardState("#DCFCE7", "#15803D", "CONNECTED | $status ($zone)", details)
        }
    }

    override fun onDestroy() {
        try {
            locationManager.removeUpdates(locationListener)
        } catch (_: Exception) {
        }
        super.onDestroy()
    }
}
