package org.stemflow.app

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.app.Dialog
import android.app.StatusBarManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.Icon
import android.media.projection.MediaProjectionManager
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.LinearLayout.LayoutParams
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast

/**
 * Three tabs over a now-playing strip:
 *  - Stems: on/off, the source, and the mixer: a strip per instrument that's split out;
 *  - Loops: loop the last bars, the loop view and its edits, meter and feel;
 *  - Bookmarks: saved loops grouped by recording; tap to go back there.
 * The strip says what is playing and whether it's live or a loop, with Save and Live
 * (or a quick "Loop 4") always at hand.
 *
 * Everything about looping (the Loops and Bookmarks tabs, the strip's Pause and Save,
 * the stems-only switch) is the loop panel shared with the desktop
 * (src/loopdeck/panel.rs), drawn by LoopPanel.kt; this screen only says where each of
 * its rows goes. The mixer is the desktop's too (src/mixer.rs), drawn by MixPanel.kt;
 * what's set once and left alone is behind the gear.
 */
class MainActivity : Activity() {
    // the brand's colours (src/palette.rs), as this screen uses them
    internal val bg = Palette.DARK
    internal val surface = Palette.GROUND
    internal val raised = Palette.BUTTON
    internal val line = Palette.PRESSED
    internal val ink = Palette.INK
    internal val muted = Palette.SOFT
    internal val accent = Palette.GREEN
    /// What stands out from the accent (the Live button).
    internal val live = Palette.LIVE
    internal val onAccent = Palette.DARK
    internal val bar = Palette.SIDE

    private val ui = Handler(Looper.getMainLooper())

    // tabs
    private val pages = mutableListOf<View>()
    private val tabButtons = mutableListOf<TextView>()
    private var tab = 1

    // Stems
    private lateinit var power: Switch
    private lateinit var onLine: TextView
    private lateinit var mix: MixPanel
    private lateinit var sourcePicker: Picker
    private var sourcePkgs = listOf<String?>()
    /** Behind the gear. */
    private lateinit var settings: Dialog

    // Loops: the loop panel's rows go in these
    private lateinit var loopDesc: TextView
    private lateinit var loopsBox: LinearLayout
    private lateinit var bookmarksBox: LinearLayout
    private lateinit var stemsLoopBox: LinearLayout
    private lateinit var nowBox: LinearLayout
    private lateinit var stripBox: LinearLayout
    private lateinit var panel: LoopPanel

    // now playing
    private lateinit var npOff: TextView
    private lateinit var npLive: Button
    private lateinit var npLoop: Button

    private val tick = object : Runnable {
        override fun run() { refresh(); ui.postDelayed(this, 300) }
    }
    private val loopTick = object : Runnable {
        override fun run() { panel.tick(); ui.postDelayed(this, 40) }
    }

    internal fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    // ---------------------------------------------------------------- building blocks

    internal fun rounded(color: Int, radius: Int, stroke: Int = 0) = GradientDrawable().apply {
        setColor(color)
        cornerRadius = dp(radius).toFloat()
        if (stroke != 0) setStroke(dp(1), stroke)
    }

    internal fun label(s: String, size: Float = 15f, color: Int = ink, bold: Boolean = false) = TextView(this).apply {
        text = s
        textSize = size
        setTextColor(color)
        if (bold) typeface = Typeface.DEFAULT_BOLD
    }

    private fun lp(w: Int = LayoutParams.MATCH_PARENT, h: Int = LayoutParams.WRAP_CONTENT, weight: Float = 0f) =
        LayoutParams(w, h, weight)

    private fun row(vararg views: View, gap: Int = 8) = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        views.forEachIndexed { i, v ->
            addView(v)
            if (i > 0) (v.layoutParams as? LayoutParams)?.leftMargin = dp(gap)
        }
    }

    private fun column(vararg views: View) = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        views.forEach { addView(it) }
    }

    /** A filled button (`primary`: the accent) or an outlined chip. */
    internal fun button(s: String, primary: Boolean = false, chip: Boolean = false, weight: Float = 1f, onClick: () -> Unit) =
        Button(this).apply {
            text = s
            isAllCaps = false
            textSize = if (chip) 13f else 14f
            stateListAnimator = null
            minHeight = 0
            minimumHeight = 0
            setPadding(dp(14), 0, dp(14), 0)
            layoutParams = lp(if (weight > 0) 0 else LayoutParams.WRAP_CONTENT, dp(if (chip) 38 else 46), weight)
            style(this, primary, chip)
            setOnClickListener { onClick(); refresh() }
        }

    /** `lit`: the colour while it's on (an instrument's own, or the accent). */
    internal fun style(b: Button, on: Boolean, chip: Boolean, lit: Int = accent) {
        b.background = when {
            on -> rounded(lit, if (chip) 19 else 12)
            chip -> rounded(Color.TRANSPARENT, 19, line)
            else -> rounded(raised, 12)
        }
        b.setTextColor(if (on) onAccent else ink)
    }

    internal fun slider(max: Int) = SeekBar(this).apply {
        this.max = max
        layoutParams = lp(0, LayoutParams.WRAP_CONTENT, 1f)
        progressTintList = ColorStateList.valueOf(accent)
        thumbTintList = ColorStateList.valueOf(accent)
        progressBackgroundTintList = ColorStateList.valueOf(muted) // (drawn faint)
    }

    /**
     * A choice shown as "value ▾" that opens a list (the platform dropdown's box and
     * type don't fit this screen).
     */
    private inner class Picker(
        val title: String,
        val items: () -> List<String>,
        val selected: () -> Int,
        val onPick: (Int) -> Unit,
    ) {
        val view: Button = button("", chip = true, weight = 0f) { open() }.apply {
            isSingleLine = true
            ellipsize = android.text.TextUtils.TruncateAt.END
            background = null
            setPadding(dp(8), 0, 0, 0)
        }

        private fun open() {
            val list = items()
            if (list.isEmpty()) return
            AlertDialog.Builder(this@MainActivity)
                .setTitle(title)
                .setSingleChoiceItems(list.toTypedArray(), selected()) { d, w ->
                    d.dismiss(); onPick(w); update(); refresh()
                }
                .show()
        }

        fun update() {
            view.text = "$title ${items().getOrNull(selected()) ?: "—"}  ▾"
        }
    }

    private fun header(title: String, right: View) = row(
        label(title, 22f, bold = true).apply { layoutParams = lp(0, LayoutParams.WRAP_CONTENT, 1f) },
        right,
    ).apply { setPadding(dp(20), dp(18), dp(20), dp(6)) }

    private fun page(vararg views: View) = ScrollView(this).apply {
        isFillViewport = true
        addView(column(*views).apply { setPadding(0, 0, 0, dp(16)) })
    }

    // ---------------------------------------------------------------- the screens

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Log.init(this)
        Mix.load(this)
        Control.loadBeats(this)
        tab = getPreferences(Context.MODE_PRIVATE).getInt("tab", 1)
        window.statusBarColor = bg
        window.navigationBarColor = bar

        val pagesFrame = FrameLayout(this).apply { layoutParams = lp(LayoutParams.MATCH_PARENT, 0, 1f) }
        listOf(stemsPage(), loopsPage(), bookmarksPage()).forEach {
            pages += it
            pagesFrame.addView(it, FrameLayout.LayoutParams(FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT))
        }

        setContentView(LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            fitsSystemWindows = true
            setBackgroundColor(bg)
            addView(pagesFrame)
            addView(nowPlaying())
            addView(tabBar())
        })
        panel = LoopPanel(this, ::placeRow, ::sendLoop, { bins ->
            val h = CaptureService.looper
            if (h == 0L || !CaptureService.running) null
            else Native.looperView(h, bins).takeIf { it.size >= 14 }?.let { it to CaptureService.unheardFrames() * Control.speed }
        }, compact = setOf("now", "strip"))
        showTab(tab)
    }

    /** Where the loop panel's rows go: the strip, the Stems tab, Bookmarks, Loops. */
    private fun placeRow(id: String): LinearLayout = when (id) {
        "now" -> nowBox
        "strip" -> stripBox
        "bookmarks", "share", "sync", "qr", "scan", "pair", "unpair" -> bookmarksBox
        "stems_only", "mono" -> stemsLoopBox
        else -> loopsBox
    }

    /** The loop panel's lines, to the deck. */
    private fun sendLoop(lines: List<String>) {
        for (l in lines) {
            val w = l.removePrefix("loop ").trim()
            if (w.startsWith("save") && !NowPlaying.granted(this)) { askAccess(); return }
            val off = w.startsWith("recall") && !CaptureService.running
            val err = Loops.send(this, l)
            if (err != null) { Toast.makeText(this, err, Toast.LENGTH_LONG).show(); return }
            if (off) start() // switch on; the bookmark is recalled once the audio flows
            if (w.startsWith("recall") || w.firstOrNull()?.isDigit() == true) showTab(1)
        }
        refresh()
    }

    private fun stemsPage(): View {
        power = Switch(this).apply {
            thumbTintList = ColorStateList.valueOf(accent)
            setOnClickListener { if (isChecked) start() else stop() }
        }
        onLine = label("", 13f, muted).apply { maxLines = 3; ellipsize = android.text.TextUtils.TruncateAt.END }
        onLine.layoutParams = lp(0, weight = 1f)
        sourcePicker = Picker("From", { listOf("any app") + sourceLabels },
            // An uninstalled pick isn't in the list: "any app", as Sources.current.
            { sourcePkgs.indexOf(Sources.picked(this)).coerceAtLeast(0) }) { pos ->
            // While on, the capture helper follows the pick (CaptureService.readHelper).
            val pkg = sourcePkgs.getOrNull(pos)
            if (pkg != Sources.picked(this)) Sources.select(this, Sources.apps(this).firstOrNull { it.pkg == pkg })
        }
        val gear = android.widget.ImageButton(this).apply {
            setImageResource(R.drawable.ic_settings)
            imageTintList = ColorStateList.valueOf(muted)
            background = null
            contentDescription = "Settings"
            layoutParams = lp(dp(44), dp(44))
            setOnClickListener { settings.show() }
        }
        // (the mixer's and the loop panel's settings: MixPanel, `placeRow`)
        val mixSetup = column()
        stemsLoopBox = column()
        settings = settingsSheet(mixSetup)
        mix = MixPanel(this, mixSetup, ::sendMix)
        mix.view.layoutParams = lp(LayoutParams.MATCH_PARENT, 0, 1f)
        return page(
            header("Stems", row(gear, power, gap = 4)),
            row(onLine, sourcePicker.view).apply { setPadding(dp(20), 0, dp(20), 0) },
            mix.view,
        )
    }

    /** Set once and left alone: the model, mono, only stemming loops, the tile. */
    private fun settingsSheet(mixSetup: View): Dialog {
        val sheet = column()
        val d = Dialog(this).apply { requestWindowFeature(android.view.Window.FEATURE_NO_TITLE) }
        sheet.apply {
            background = rounded(bg, 22)
            setPadding(0, 0, 0, dp(16))
            addView(header("Settings", button("Done", primary = true, chip = true, weight = 0f) { d.dismiss() }))
            addView(stemsLoopBox)
            addView(mixSetup)
            addView(row(
                button("Add quick tile", chip = true) { addTile() },
                button("Use screen capture", chip = true) { d.dismiss(); startProjection() },
            ).apply { setPadding(dp(16), dp(14), dp(16), 0) })
        }
        d.setContentView(ScrollView(this).apply { addView(sheet) })
        d.window?.apply {
            setBackgroundDrawable(null)
            setGravity(Gravity.BOTTOM)
            setLayout(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
        }
        return d
    }

    /** The mixer panel's lines, to the core. */
    private fun sendMix(lines: List<String>) {
        for (l in lines) Mix.send(l)?.let { Toast.makeText(this, it, Toast.LENGTH_LONG).show(); return }
        refresh()
    }

    private fun loopsPage(): View {
        loopDesc = label("", 13f, muted).apply {
            gravity = Gravity.END
            maxLines = 2
            ellipsize = android.text.TextUtils.TruncateAt.END
        }
        loopsBox = column()
        val head = header("Loops", loopDesc)
        // a long mix wraps; the title doesn't
        head.getChildAt(0).layoutParams = lp(LayoutParams.WRAP_CONTENT)
        loopDesc.layoutParams = lp(0, weight = 1f).apply { leftMargin = dp(16) }
        return page(head, loopsBox)
    }

    private fun bookmarksPage(): View {
        bookmarksBox = column().apply { setPadding(dp(4), dp(18), dp(4), 0) }
        val foot = label(
            "Tap a loop to go back there: the player seeks a few seconds before it, you hear the run-up, " +
                "and the loop comes back with its bars. Long-press to share, rename or delete.",
            12f, muted,
        ).apply { setPadding(dp(20), dp(14), dp(20), 0) }
        return page(bookmarksBox, foot)
    }

    private fun nowPlaying(): View {
        npOff = label("", 14f, bold = true).apply { isSingleLine = true; ellipsize = android.text.TextUtils.TruncateAt.END }
        nowBox = column()
        stripBox = column()
        npLive = button("Live", primary = true, chip = true, weight = 0f) { sendLoop(listOf("loop live")) }
        style(npLive, true, true, live)
        npLoop = button("Loop 4", primary = true, chip = true, weight = 0f) { sendLoop(listOf("loop 4")) }
        val texts = column(npOff, nowBox).apply { layoutParams = lp(0, LayoutParams.WRAP_CONTENT, 1f) }
        val icon = android.widget.ImageView(this).apply {
            setImageResource(R.drawable.ic_now_playing)
            imageTintList = ColorStateList.valueOf(accent)
            background = rounded(raised, 8)
            setPadding(dp(8), dp(8), dp(8), dp(8))
            layoutParams = lp(dp(36), dp(36))
        }
        return row(icon, texts, stripBox, npLive, npLoop, gap = 6).apply {
            background = rounded(surface, 14)
            setPadding(dp(14), dp(8), dp(10), dp(8))
            layoutParams = lp().apply { setMargins(dp(12), dp(6), dp(12), dp(8)) }
        }
    }

    private fun tabBar(): View {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setBackgroundColor(bar)
            layoutParams = lp(LayoutParams.MATCH_PARENT, dp(62))
        }
        val icons = listOf(R.drawable.ic_tab_stems, R.drawable.ic_tab_loops, R.drawable.ic_tab_bookmarks)
        listOf("Stems", "Loops", "Bookmarks").forEachIndexed { i, name ->
            val t = label(name, 12f).apply {
                gravity = Gravity.CENTER
                layoutParams = lp(0, LayoutParams.MATCH_PARENT, 1f)
                setCompoundDrawablesWithIntrinsicBounds(0, icons[i], 0, 0)
                compoundDrawablePadding = dp(2)
                setPadding(0, dp(7), 0, dp(5))
                isClickable = true
                setOnClickListener { showTab(i) }
            }
            tabButtons += t
            bar.addView(t)
        }
        return bar
    }

    private fun showTab(i: Int) {
        tab = i
        getPreferences(Context.MODE_PRIVATE).edit().putInt("tab", i).apply()
        pages.forEachIndexed { k, v -> v.visibility = if (k == i) View.VISIBLE else View.GONE }
        tabButtons.forEachIndexed { k, t ->
            t.setTextColor(if (k == i) accent else muted)
            t.compoundDrawableTintList = ColorStateList.valueOf(if (k == i) accent else muted)
            t.typeface = if (k == i) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
        }
    }

    override fun onResume() { super.onResume(); Mix.load(this); loadSources(); ui.post(tick); ui.post(loopTick); Loops.sync(this, visible = true) }
    override fun onPause() { super.onPause(); ui.removeCallbacks(tick); ui.removeCallbacks(loopTick); Loops.sync(this, visible = false) }

    private var sourceLabels = listOf<String>()

    private fun loadSources() {
        val apps = Sources.apps(this)
        sourcePkgs = listOf<String?>(null) + apps.map { it.pkg }
        sourceLabels = apps.map { it.label }
        sourcePicker.update()
    }

    // ---------------------------------------------------------------- refreshing

    private fun refresh() {
        val running = CaptureService.running
        power.isChecked = running
        val s = CaptureService.status
        mix.render(Native.mixPanel(if (running) s.lines().joinToString(" · ") else ""))
        mix.view.alpha = if (running) 1f else 0.6f // (it can be set up while off)
        onLine.text = when {
            mix.notice.isNotEmpty() -> mix.notice
            running && s.contains('\n') -> "On" // (the numbers are in the settings)
            running && s.endsWith("paused") -> "On · paused"
            s != "Off" -> s // "Loading…", ...; an error stays on screen
            Native.mixModel().isEmpty() -> "No model on the phone"
            else -> "Off · ${Shizu.state()}"
        }
        onLine.setTextColor(if (mix.notice.isNotEmpty()) live else muted)
        loopDesc.text = Mix.describe()

        panel.render(Loops.panel(this))
        refreshNowPlaying()
    }

    /** The strip: the panel's song line, Pause and Save, and Live or a quick Loop 4. */
    private fun refreshNowPlaying() {
        val st = Loops.state()
        val on = st != null
        npOff.visibility = if (on) View.GONE else View.VISIBLE
        nowBox.visibility = if (on) View.VISIBLE else View.GONE
        stripBox.visibility = if (on) View.VISIBLE else View.GONE
        npOff.text = when {
            !CaptureService.running -> "Off · switch on under Stems"
            CaptureService.loopStatus.isNotEmpty() -> CaptureService.loopStatus
            else -> "Loading the bar finder…"
        }
        val looping = st?.optBoolean("playing") == true
        val busy = st?.optBoolean("recalling") == true || st?.optBoolean("finding") == true || st?.optBoolean("tail") == true
        npLive.visibility = if (looping || busy) View.VISIBLE else View.GONE
        npLoop.visibility = if (on && !looping && !busy) View.VISIBLE else View.GONE
    }

    // ---------------------------------------------------------------- actions

    /** Saving needs to know the song: ask for notification access first. */
    private fun askAccess() {
        AlertDialog.Builder(this)
            .setTitle("Allow notification access")
            .setMessage("Bookmarks need to know which song is playing and where, and to seek it later. " +
                "Android only lets an app read the player for that with notification access " +
                "(stemflow doesn't read your notifications).\n\nTurn on \"stemflow bookmarks\", then make the loop again.")
            .setPositiveButton("Open settings") { _, _ ->
                startActivity(Intent(android.provider.Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun notificationsOk(): Boolean {
        if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED) return true
        requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 1)
        return false
    }

    private fun start() {
        if (!notificationsOk()) return
        val go = {
            CaptureService.status = "Starting…"
            startForegroundService(Intent(this, CaptureService::class.java)); Unit
        }
        if (Shizu.available() && !Shizu.granted()) Shizu.request { go() } else go()
    }

    private fun stop() = stopService(Intent(this, CaptureService::class.java))

    /** For apps that allow playback capture: no helper needed, but the original keeps playing. */
    private fun startProjection() {
        if (CaptureService.running || !notificationsOk()) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 2)
            return
        }
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        @Suppress("DEPRECATION")
        startActivityForResult(mpm.createScreenCaptureIntent(), 2)
    }

    private fun addTile() {
        getSystemService(StatusBarManager::class.java).requestAddTileService(
            ComponentName(this, StemTile::class.java), "stemflow",
            Icon.createWithResource(this, R.drawable.ic_stemflow), mainExecutor,
        ) {}
    }

    @Deprecated("plain Activity, no androidx")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        if (requestCode != 2 || resultCode != RESULT_OK || data == null) return
        startForegroundService(
            Intent(this, CaptureService::class.java).putExtra("code", resultCode).putExtra("data", data)
        )
    }
}
