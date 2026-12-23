package com.vitalguard.tester

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import org.json.JSONArray
import org.json.JSONObject
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

object TelemetryClient {

    fun getDefaultDeviceId(): String {
        val mfg = (Build.MANUFACTURER ?: "").trim()
        val model = (Build.MODEL ?: "").trim()
        val raw = when {
            model.isEmpty() -> "VG_001"
            mfg.isNotEmpty() && !model.startsWith(mfg, ignoreCase = true) -> "${mfg}_${model}"
            else -> model
        }
        val cleaned = raw.replace(Regex("[^A-Za-z0-9_.-]+"), "_").trim('_')
        return cleaned.ifEmpty { "VG_001" }
    }

    fun httpPostJson(urlStr: String, body: JSONObject): Pair<Int, String> {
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

    fun callGradio6Telemetry(
        baseUrl: String,
        deviceId: String,
        lat: Double,
        lng: Double,
        fallFlag: Int
    ): JSONObject {
        val gradioPayload = JSONObject().apply {
            put("data", JSONArray().apply {
                put(deviceId)
                put(lat)
                put(lng)
                put(1850)
                put(fallFlag)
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
        return JSONArray(dataLine.removePrefix("data:").trim()).getJSONObject(0)
    }

    fun sendTelemetry(
        baseUrl: String,
        deviceId: String,
        lat: Double,
        lng: Double,
        fallFlag: Int = 0
    ): JSONObject {
        val body = JSONObject().apply {
            put("device_id", deviceId)
            put("lat", lat)
            put("lng", lng)
            put("gsr", 1850)
            put("fall_flag", fallFlag)
        }
        val (code, resp) = httpPostJson("$baseUrl/gradio_api/jcsti/telemetry", body)
        return if (code in 200..299 && resp.trim().startsWith("{")) {
            JSONObject(resp)
        } else {
            callGradio6Telemetry(baseUrl, deviceId, lat, lng, fallFlag)
        }
    }

    @Suppress("DEPRECATION")
    fun triggerUnsafeVibration(context: Context) {
        try {
            val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                vm?.defaultVibrator
            } else {
                context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
            }
            if (vibrator?.hasVibrator() != true) return
            val pattern = longArrayOf(0, 280, 140, 280, 140, 420)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
            } else {
                vibrator.vibrate(pattern, -1)
            }
        } catch (_: Exception) {
        }
    }
}
