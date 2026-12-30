package org.stemflow.app

import android.content.Context
import android.content.Intent
import android.media.MediaMetadata
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.SystemClock
import android.view.KeyEvent

/**
 * The headphones' buttons and other media keys, while stemflow is on. Android gives them
 * to the app that started playing last and has a media session. While a loop plays that's
 * us, not the paused player, whose session Android forgets after a while: a session of our
 * own gets them, and they pause what's heard. (Live they mostly go to the player still,
 * which started later; the deck notices that at once, by its sound: `Native.deckHear`.)
 *
 * It isn't tied to a notification, so the player's controls stay the only ones in the
 * shade. The headphones and the car show the player's song from it.
 */
class MediaKeys(private val c: Context) {
    private val session = MediaSession(c, "stemflow")
    private var playing: Boolean? = null
    private var shown: MediaMetadata? = null

    init {
        session.setCallback(object : MediaSession.Callback() {
            override fun onMediaButtonEvent(i: Intent): Boolean {
                @Suppress("DEPRECATION")
                val e = i.getParcelableExtra<KeyEvent>(Intent.EXTRA_KEY_EVENT) ?: return false
                // PLAY_PAUSE at once and by what's heard now; the rest (and a headset
                // hook's double press) as Android does it, through the calls below
                if (e.keyCode != KeyEvent.KEYCODE_MEDIA_PLAY_PAUSE) return super.onMediaButtonEvent(i)
                if (e.action == KeyEvent.ACTION_DOWN && e.repeatCount == 0) press(null)
                return true
            }

            override fun onPlay() = press(true)
            override fun onPause() = press(false)
            override fun onStop() = press(false)
            override fun onSkipToNext() { NowPlaying.controller(c)?.transportControls?.skipToNext() }
            override fun onSkipToPrevious() { NowPlaying.controller(c)?.transportControls?.skipToPrevious() }
        })
        update()
        session.isActive = true
    }

    /** `play`: which it asks for; null: the other of what it is. */
    private fun press(play: Boolean?) {
        val now = CaptureService.sounding(c)
        Log.i(CaptureService.TAG, "media key: ${when (play) { null -> "play/pause"; true -> "play"; else -> "pause" }}, ${if (now) "playing" else "paused"}")
        if (play != now) CaptureService.playPause(c)
        update()
    }

    /** What's heard and what plays, for whoever shows it (some headphones send play or
     *  pause by what they were last told). */
    @Synchronized fun update() {
        val now = CaptureService.sounding(c)
        val ctl = NowPlaying.controller(c)
        val md = ctl?.metadata
        if (md != null && md != shown) {
            shown = md
            session.setMetadata(md)
        }
        if (now == playing) return
        playing = now
        session.setPlaybackState(
            PlaybackState.Builder()
                .setActions(
                    PlaybackState.ACTION_PLAY or PlaybackState.ACTION_PAUSE or PlaybackState.ACTION_PLAY_PAUSE or
                        PlaybackState.ACTION_SKIP_TO_NEXT or PlaybackState.ACTION_SKIP_TO_PREVIOUS,
                )
                .setState(
                    if (now) PlaybackState.STATE_PLAYING else PlaybackState.STATE_PAUSED,
                    ctl?.let { NowPlaying.positionMs(it) } ?: PlaybackState.PLAYBACK_POSITION_UNKNOWN,
                    if (now) 1f else 0f, SystemClock.elapsedRealtime(),
                )
                .build(),
        )
    }

    /** Off while we send a media key to the player ourselves: it mustn't come back to us. */
    fun aside(on: Boolean) { session.isActive = !on }

    fun release() = session.release()
}
