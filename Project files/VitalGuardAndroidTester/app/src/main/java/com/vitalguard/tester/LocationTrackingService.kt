package com.vitalguard.tester

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import androidx.core.app.ActivityCompat
import androidx.core.app.NotificationCompat
import kotlin.concurrent.thread

class LocationTrackingService : Service() {

    companion object {
        const val ACTION_UPDATE = "com.vitalguard.tester.LOCATION_UPDATE"
        const val EXTRA_JSON = "extra_json"
        const val EXTRA_LAT = "extra_lat"
        const val EXTRA_LNG = "extra_lng"
        const val EXTRA_PROVIDER = "extra_provider"
        const val EXTRA_ACC = "extra_acc"
        const val EXTRA_SERVER_URL = "extra_server_url"
        const val EXTRA_DEVICE_ID = "extra_device_id"
        private const val CHANNEL_ID = "jcsti_gps_channel"
        private const val NOTIF_ID = 7001
    }

    private lateinit var locationManager: LocationManager
    private val handler = Handler(Looper.getMainLooper())
    private var serverUrl: String = "https://iamsayanmandal-jcsti.hf.space"
    private var deviceId: String = TelemetryClient.getDefaultDeviceId()
    private var lastLat: Double? = null
    private var lastLng: Double? = null
    private var lastProvider: String = "gps"
    private var lastAcc: Float = 0f
    private var isSending = false

    private val listener = LocationListener { loc ->
        updateLoc(loc)
    }

    private val tickRunnable = object : Runnable {
        override fun run() {
            pushLatestLocation()
            handler.postDelayed(this, 5000L)
        }
    }

    override fun onCreate() {
        super.onCreate()
        locationManager = getSystemService(LOCATION_SERVICE) as LocationManager
        createChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        intent?.getStringExtra(EXTRA_SERVER_URL)?.let { if (it.isNotBlank()) serverUrl = it.trimEnd('/') }
        intent?.getStringExtra(EXTRA_DEVICE_ID)?.let { if (it.isNotBlank()) deviceId = it.trim() }

        startForeground(NOTIF_ID, buildNotification("JCSTI Background GPS active ($deviceId)"))
        registerGpsListeners()
        handler.removeCallbacks(tickRunnable)
        handler.post(tickRunnable)
        return START_STICKY
    }

    private fun updateLoc(loc: Location) {
        lastLat = loc.latitude
        lastLng = loc.longitude
        lastProvider = loc.provider ?: "gps"
        lastAcc = loc.accuracy
    }

    private fun registerGpsListeners() {
        val fine = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val coarse = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!fine && !coarse) return

        for (p in locationManager.getProviders(true)) {
            if (p == LocationManager.PASSIVE_PROVIDER) continue
            try {
                locationManager.requestLocationUpdates(p, 2000L, 1f, listener)
                val cached = locationManager.getLastKnownLocation(p)
                if (cached != null && (lastLat == null || cached.time > System.currentTimeMillis() - 60000L)) {
                    updateLoc(cached)
                }
            } catch (_: Exception) {
            }
        }
    }

    private fun pushLatestLocation() {
        val lat = lastLat ?: return
        val lng = lastLng ?: return
        if (isSending) return
        isSending = true

        thread {
            try {
                val json = TelemetryClient.sendTelemetry(serverUrl, deviceId, lat, lng, 0)
                val status = json.optString("status", "SAFE")
                val zone = json.optString("zone", "GREEN")
                val area = json.optString("area", "Campus")

                if (status == "UNSAFE" || zone == "RED" || json.optInt("buzzer", 0) == 1) {
                    TelemetryClient.triggerUnsafeVibration(this)
                }

                val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
                mgr.notify(NOTIF_ID, buildNotification("$deviceId: $status ($zone) • $area"))

                sendBroadcast(Intent(ACTION_UPDATE).apply {
                    setPackage(packageName)
                    putExtra(EXTRA_JSON, json.toString())
                    putExtra(EXTRA_LAT, lat)
                    putExtra(EXTRA_LNG, lng)
                    putExtra(EXTRA_PROVIDER, lastProvider)
                    putExtra(EXTRA_ACC, lastAcc)
                })
            } catch (_: Exception) {
            } finally {
                isSending = false
            }
        }
    }

    private fun createChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "JCSTI Live GPS Tracking",
                NotificationManager.IMPORTANCE_LOW
            )
            (getSystemService(NOTIFICATION_SERVICE) as NotificationManager).createNotificationChannel(ch)
        }
    }

    private fun buildNotification(text: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("JCSTI Safety Shield Active")
            .setContentText(text)
            .setSmallIcon(R.drawable.jcsti_logo)
            .setContentIntent(openIntent)
            .setOngoing(true)
            .build()
    }

    override fun onDestroy() {
        handler.removeCallbacks(tickRunnable)
        try {
            locationManager.removeUpdates(listener)
        } catch (_: Exception) {
        }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
