package org.stemflow.app

import android.content.Context

/** The loop's options, kept in the app's settings (the deck has them while it's up). */
object Control {
    /** A click over the loop (higher on bar 1), and the bar finder's hints. */
    @Volatile var click = false
    /** Beats per bar, 0 = auto (3-7). */
    @Volatile var meter = 0
    /** 1 = as decoded, 0.5 = half time, 2 = double time. */
    @Volatile var feel = 1f
    /** Loop practice speed (1 = as recorded), transposition (semitones), and whether
     *  slowing down keeps the pitch. */
    @Volatile var speed = 1f
    @Volatile var semis = 0f
    @Volatile var keepPitch = true
    /** Capture only, and separate just the loops: the buffer fills with the plain
     *  mix at once (no separator lag, little battery); a loop is stemmed when made. */
    @Volatile var stemsOnLoop = false

    fun loadBeats(c: Context) {
        val p = c.getSharedPreferences("beats", Context.MODE_PRIVATE)
        click = p.getBoolean("click", false)
        meter = p.getInt("meter", 0)
        feel = p.getFloat("feel", 1f)
        speed = p.getFloat("speed", 1f)
        semis = p.getFloat("semis", 0f)
        keepPitch = p.getBoolean("keep_pitch", true)
        stemsOnLoop = p.getBoolean("stems_on_loop", false)
    }

    fun saveBeats(c: Context) {
        c.getSharedPreferences("beats", Context.MODE_PRIVATE).edit()
            .putBoolean("click", click).putInt("meter", meter).putFloat("feel", feel)
            .putFloat("speed", speed).putFloat("semis", semis).putBoolean("keep_pitch", keepPitch)
            .putBoolean("stems_on_loop", stemsOnLoop).apply()
    }

    fun describeBeats() = "click " + (if (click) "on" else "off") +
        " · " + (if (meter == 0) "auto meter" else "$meter/bar") +
        when (feel) { 0.5f -> " · half time"; 2f -> " · double time"; else -> "" }
}
