package org.stemflow.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.LinearLayout.LayoutParams
import android.widget.SeekBar
import android.widget.TextView
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * The mixer panel (src/mixer.rs), drawn for a thumb: the strips the Mac and GNOME menus
 * draw, from the same JSON, sending the same `mix ...` lines. A strip per instrument
 * that's split out, then what's left in the band to split out. (`cargo test` checks that
 * every field of the panel is read here, but for what the phone's other tabs show.)
 *
 * `setup` is where the settings behind the gear go.
 */
class MixPanel(
    private val a: MainActivity,
    setup: ViewGroup,
    private val send: (List<String>) -> Unit,
) {
    private var j = JSONObject()
    private val strips = mutableListOf<Strip>()
    private var stripShape = ""
    private var restShape = ""
    private val stripBox = LinearLayout(a).apply { orientation = LinearLayout.VERTICAL }
    private val restTitle = a.label("", 13f, a.muted)
    private val restBox = Flow(a, a.dp(8))
    private val full = a.button("") { j.optJSONObject("full")?.let { send(lines(it)) } }
    private val settings = LoopPanel(a, { setup }, send, { null }, lists = setOf("model"))

    val view: View = LinearLayout(a).apply {
        orientation = LinearLayout.VERTICAL
        // (the dots' touch area reaches into the left margin)
        setPadding(a.dp(8), a.dp(6), a.dp(16), 0)
        addView(stripBox)
        val inset = { h: Int, top: Int -> LayoutParams(LayoutParams.MATCH_PARENT, h).apply { leftMargin = a.dp(8); topMargin = a.dp(top) } }
        addView(restTitle, inset(LayoutParams.WRAP_CONTENT, 16))
        addView(restBox, inset(LayoutParams.WRAP_CONTENT, 8))
        addView(View(a), LayoutParams(1, 0, 1f)) // Full mix sits at the bottom
        addView(full, inset(a.dp(46), 16))
    }

    /** What the panel has to say (a model loading, one that didn't), or "". */
    var notice = ""; private set

    private fun lines(o: JSONObject): List<String> {
        val s = o.optJSONArray("send") ?: return emptyList()
        return (0 until s.length()).map { s.getString(it) }
    }

    private fun each(s: JSONArray?) = (0 until (s?.length() ?: 0)).map { s!!.getJSONObject(it) }

    fun render(json: String) {
        j = try { JSONObject(json) } catch (e: Exception) { return }
        notice = if (j.optBoolean("notice")) j.optString("subtitle") else ""
        val ss = each(j.optJSONArray("strips"))
        val shape = ss.joinToString { it.optString("id") }
        if (shape != stripShape) {
            // the ones that stay keep their views (one may be under a finger)
            stripShape = shape
            val had = strips.associateBy { it.id }
            strips.clear()
            stripBox.removeAllViews()
            for (s in ss) {
                val v = had[s.optString("id")] ?: Strip(s.optString("id"))
                strips += v
                stripBox.addView(v.view, LayoutParams(LayoutParams.MATCH_PARENT, a.dp(52)).apply { topMargin = a.dp(8) })
            }
        }
        ss.forEachIndexed { i, s -> strips[i].update(s) }
        val rest = j.optJSONArray("rest")
        restTitle.text = j.optString("rest_title")
        restTitle.visibility = if ((rest?.length() ?: 0) > 0) View.VISIBLE else View.GONE
        if (rest.toString() != restShape) {
            restShape = rest.toString()
            restBox.removeAllViews()
            for (r in each(rest)) restBox.addView(a.button("+ " + r.optString("label"), chip = true, weight = 0f) { send(lines(r)) }.apply {
                background = a.rounded(Palette.DIM, 22)
                setTextColor(color(r, "bright"))
                textSize = 14f
                contentDescription = r.optString("tip")
                layoutParams = ViewGroup.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, a.dp(44))
            })
        }
        val f = j.optJSONObject("full") ?: JSONObject()
        full.text = f.optString("label")
        full.isEnabled = f.optBoolean("enabled")
        full.alpha = if (full.isEnabled) 1f else 0.45f
        settings.render(JSONObject().put("rows", j.optJSONArray("setup") ?: JSONArray()).toString())
    }

    private fun color(o: JSONObject, k: String) = Color.parseColor(o.optString(k))

    /** One strip: ● back into the band, the level, mute, solo. */
    private inner class Strip(val id: String) {
        private var s = JSONObject()
        private val dot = View(a)
        private val fold = FrameLayout(a).apply {
            addView(dot, FrameLayout.LayoutParams(a.dp(18), a.dp(18), Gravity.CENTER))
            setOnClickListener { s.optJSONObject("fold")?.let { send(lines(it)) } }
        }
        private val bar = LevelBar(a) { v -> send(listOf(s.optString("send").replace("{v}", "%.3f".format(java.util.Locale.ROOT, v)))) }
        private val mute = toggle("M", "mute")
        private val solo = toggle("S", "solo")
        val view = LinearLayout(a).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(fold, LayoutParams(a.dp(36), LayoutParams.MATCH_PARENT))
            addView(bar, LayoutParams(0, LayoutParams.MATCH_PARENT, 1f))
            for (b in listOf(mute, solo)) addView(b, LayoutParams(a.dp(44), LayoutParams.MATCH_PARENT).apply { leftMargin = a.dp(5) })
        }

        private fun toggle(name: String, key: String): Button = a.button(name, weight = 0f) { s.optJSONObject(key)?.let { send(lines(it)) } }.apply {
            setPadding(0, 0, 0, 0)
            minWidth = 0
            minimumWidth = 0
            typeface = Typeface.DEFAULT_BOLD
        }

        fun update(s: JSONObject) {
            this.s = s
            val bright = color(s, "bright")
            bar.update(s, j.optDouble("max", 2.0).toFloat(), j.optDouble("knee", 0.7).toFloat(), color(s, "fill"), bright)
            // the band keeps the dot's room, so the bars line up
            val f = s.optJSONObject("fold")
            fold.visibility = if (f != null) View.VISIBLE else View.INVISIBLE
            fold.contentDescription = f?.optString("tip")
            dot.background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(if (f?.optBoolean("on") == true) bright else Color.TRANSPARENT)
                setStroke(a.dp(2), bright)
            }
            for ((b, key) in listOf(mute to "mute", solo to "solo")) {
                val t = s.optJSONObject(key) ?: JSONObject()
                val on = t.optBoolean("on")
                b.background = a.rounded(if (on) bright else Palette.DIM, 10)
                b.setTextColor(if (on) a.onAccent else a.muted)
                b.contentDescription = t.optString("tip")
                b.isSelected = on
            }
        }
    }
}

/**
 * An instrument's level: one thick bar with its name and its % inside, as in the desktop
 * menus. It runs to `max`, with the original level (1) at a notch, `knee` of the way
 * along. (A SeekBar underneath: it knows a drag from the page scrolling, and says itself
 * to a screen reader.)
 */
class LevelBar(context: Context, private val onChange: (Float) -> Unit) : SeekBar(context) {
    private val d = resources.displayMetrics.density
    private var name = ""
    private var text = ""
    private var loading = false
    private var level = 1f
    private var top = 2f
    private var knee = 0.7f
    private var fill = 0
    private var bright = 0
    private var dragging = false
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val type = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 15f * resources.displayMetrics.scaledDensity
        typeface = Typeface.create("sans-serif-medium", Typeface.NORMAL)
        color = Palette.INK
    }
    private val outline = Path()

    init {
        max = 1000
        thumb = null
        progressDrawable = null
        background = null
        setPadding(0, 0, 0, 0)
        setOnSeekBarChangeListener(object : OnSeekBarChangeListener {
            override fun onProgressChanged(s: SeekBar, p: Int, fromUser: Boolean) {
                if (!fromUser || loading) return
                val x = p / 1000f
                level = when {
                    abs(x - knee) < 0.02f -> 1f // it catches at the original level
                    x < knee -> x / knee
                    else -> 1f + (x - knee) / (1f - knee) * (top - 1f)
                }
                text = "${(level * 100).roundToInt()}%"
                onChange(level)
                invalidate()
            }
            override fun onStartTrackingTouch(s: SeekBar) { dragging = true }
            override fun onStopTrackingTouch(s: SeekBar) { dragging = false }
        })
    }

    private fun at(v: Float) = if (v <= 1f) v * knee else knee + (v - 1f) / (top - 1f) * (1f - knee)

    fun update(s: JSONObject, max: Float, knee: Float, fill: Int, bright: Int) {
        name = s.optString("label")
        loading = s.optBoolean("loading")
        isEnabled = !loading
        top = max
        this.knee = knee
        this.fill = fill
        this.bright = bright
        if (!dragging) {
            level = s.optDouble("level", 1.0).toFloat()
            progress = (at(level) * 1000).roundToInt()
            text = if (loading) "loading…" else s.optString("text")
        }
        alpha = if (s.optBoolean("heard") && !loading) 1f else 0.45f
        contentDescription = "$name, $text"
        invalidate()
    }

    override fun onDraw(c: Canvas) {
        val (w, h) = width.toFloat() to height.toFloat()
        outline.rewind()
        outline.addRoundRect(0f, 0f, w, h, 12 * d, 12 * d, Path.Direction.CW)
        c.save()
        c.clipPath(outline)
        c.drawColor(Palette.TRACK)
        val x = at(level) * w
        paint.color = fill
        c.drawRect(0f, 0f, x, h, paint)
        paint.color = bright
        if (x > 0f) c.drawRect(maxOf(x - 3 * d, 0f), 0f, x, h, paint)
        paint.color = Palette.SOFT // the original level
        c.drawRect(knee * w, 0f, knee * w + d, 7 * d, paint)
        c.drawRect(knee * w, h - 7 * d, knee * w + d, h, paint)
        val y = h / 2 - (type.ascent() + type.descent()) / 2
        c.drawText(name, 12 * d, y, type)
        c.drawText(text, w - 12 * d - type.measureText(text), y, type)
        c.restore()
    }
}

/** Its children in lines, as many to a line as fit. */
class Flow(context: Context, private val gap: Int) : ViewGroup(context) {
    override fun onMeasure(w: Int, h: Int) {
        measureChildren(MeasureSpec.makeMeasureSpec(MeasureSpec.getSize(w), MeasureSpec.AT_MOST), MeasureSpec.UNSPECIFIED)
        setMeasuredDimension(MeasureSpec.getSize(w), place(MeasureSpec.getSize(w)) { _, _, _ -> })
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        place(r - l) { v, x, y -> v.layout(x, y, x + v.measuredWidth, y + v.measuredHeight) }
    }

    /** Says where each child goes; returns the height they take. */
    private fun place(width: Int, at: (View, Int, Int) -> Unit): Int {
        var x = 0
        var y = 0
        var line = 0
        for (i in 0 until childCount) {
            val v = getChildAt(i)
            if (x > 0 && x + v.measuredWidth > width) {
                x = 0
                y += line + gap
                line = 0
            }
            at(v, x, y)
            x += v.measuredWidth + gap
            line = maxOf(line, v.measuredHeight)
        }
        return y + line
    }
}
