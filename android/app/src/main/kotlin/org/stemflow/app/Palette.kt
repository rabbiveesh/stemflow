// Generated from src/palette.rs by `cargo test`: don't edit.

package org.stemflow.app

object Palette {
    /** windows, menus, cards */
    const val GROUND = 0xFF231B26.toInt()
    /** behind the cards; text on a lit button */
    const val DARK = 0xFF19131C.toInt()
    /** side columns and bars */
    const val SIDE = 0xFF1E1721.toInt()
    /** quiet or disabled buttons */
    const val DIM = 0xFF2C2330.toInt()
    /** what a slider runs in */
    const val TRACK = 0xFF352A39.toInt()
    /** buttons and hairlines */
    const val BUTTON = 0xFF3B2F40.toInt()
    /** a button under the pointer; outlines */
    const val PRESSED = 0xFF4B3D51.toInt()
    /** disabled text */
    const val FAINT = 0xFF7A6E7E.toInt()
    /** secondary text */
    const val SOFT = 0xFFBBAEBF.toInt()
    /** text */
    const val INK = 0xFFF4EEF2.toInt()
    /** on, picked, inside the loop */
    const val GREEN = 0xFFB4C98A.toInt()
    /** Live, the playhead, notices */
    const val LIVE = 0xFFE3A46F.toInt()
    /** Live under the pointer */
    const val LIVE_HOVER = 0xFFEDB88A.toInt()
    /** the logo's clef and drops */
    const val WATER = 0xFF5AA9E0.toInt()
    /** the logo's leaf */
    const val LEAF = 0xFF6DBB5F.toInt()
    /** the logo's clef and drops on a light ground */
    const val WATER_DEEP = 0xFF2A78B0.toInt()
    /** the logo's leaf on a light ground */
    const val LEAF_DEEP = 0xFF3F8A3A.toInt()
    /** the clef when the model falls behind */
    const val WARN = 0xFFF6D32D.toInt()
    /** the band's slider */
    const val BAND_FILL = 0xFF6A6070.toInt()
    /** the band's edge and name */
    const val BAND = 0xFFA79BAC.toInt()

    /** An instrument's colour, by the core's name for it: a slider's. */
    fun fill(stem: String): Int = when (stem) {
        "bass" -> 0xFF4A6F8C.toInt()
        "vocals" -> 0xFF9A5647.toInt()
        "other" -> 0xFF3F7672.toInt()
        "piano" -> 0xFF6E5A8C.toInt()
        "guitar" -> 0xFF7F6732.toInt()
        "lead_guitar" -> 0xFF7F6732.toInt()
        "rhythm_guitar" -> 0xFF5A7350.toInt()
        "drums" -> 0xFF756B58.toInt()
        "lead_piano" -> 0xFF6E5A8C.toInt()
        "comp_piano" -> 0xFF85506F.toInt()
        else -> BAND_FILL
    }

    /** The brighter one: its edge, its lit button. */
    fun bright(stem: String): Int = when (stem) {
        "bass" -> 0xFF7FA9C9.toInt()
        "vocals" -> 0xFFD08B78.toInt()
        "other" -> 0xFF78B3AD.toInt()
        "piano" -> 0xFFA893C9.toInt()
        "guitar" -> 0xFFCBAA5E.toInt()
        "lead_guitar" -> 0xFFCBAA5E.toInt()
        "rhythm_guitar" -> 0xFF93B183.toInt()
        "drums" -> 0xFFCEC2A6.toInt()
        "lead_piano" -> 0xFFA893C9.toInt()
        "comp_piano" -> 0xFFCB8FB2.toInt()
        else -> BAND
    }
}
