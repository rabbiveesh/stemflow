package org.stemflow.app

import android.content.Context
import android.content.Intent

/**
 * What the capture helper takes: everything that is playing (the default), or one
 * chosen player. The choices are the installed apps that offer a media service
 * (music and podcast players), found through the manifest's <queries>.
 *
 * Or no capture at all: Spotify Connect only. The phone is then just a speaker in
 * Spotify's device list, which needs neither Shizuku nor screen capture. (With a
 * capture route the speaker is there too, mixed into what's captured.)
 */
object Sources {
    /** The "source" preference for Spotify Connect only. */
    const val CONNECT = ":spotify-connect"

    class App(val pkg: String, val label: String, val uid: Int)

    private val actions = listOf(
        "android.media.browse.MediaBrowserService",
        "androidx.media3.session.MediaSessionService",
        "androidx.media3.session.MediaLibraryService",
    )

    fun apps(c: Context): List<App> {
        val pm = c.packageManager
        return actions
            .flatMap { pm.queryIntentServices(Intent(it), 0) }
            .map { it.serviceInfo.applicationInfo }
            .filter { it.packageName != c.packageName }
            .distinctBy { it.packageName }
            .map { App(it.packageName, pm.getApplicationLabel(it).toString(), it.uid) }
            .sortedBy { it.label.lowercase() }
    }

    private fun prefs(c: Context) = c.getSharedPreferences("models", Context.MODE_PRIVATE)

    /** Spotify Connect only, no capture. */
    fun connectOnly(c: Context) = prefs(c).getString("source", null) == CONNECT

    fun selectConnect(c: Context) = prefs(c).edit().putString("source", CONNECT).apply()

    /** The name in Spotify's device list: the phone's own (Settings > About), else its model. */
    fun speakerName(c: Context): String {
        val n = android.provider.Settings.Global.getString(c.contentResolver, android.provider.Settings.Global.DEVICE_NAME)
        return "stemflow (${n?.takeIf { it.isNotBlank() } ?: android.os.Build.MODEL})"
    }

    /** The chosen player, or null for everything (also when the choice was uninstalled). */
    fun current(c: Context): App? {
        val pkg = prefs(c).getString("source", null) ?: return null
        return apps(c).firstOrNull { it.pkg == pkg }
    }

    fun select(c: Context, app: App?) = prefs(c).edit().putString("source", app?.pkg).apply()
}
