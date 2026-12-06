package app.kimiagar.core

/** Same rules as the desktop/iPhone app (src/lib/merge.ts): import from another device without losing anything here. */
data class MergeStats(val daysAdded: Int, val daysUpdated: Int, val daysKept: Int, val othersAdded: Int)

object Merge {
    private fun <T> union(local: List<T>, incoming: List<T>, key: (T) -> String, pick: (T, T) -> T): Pair<List<T>, Int> {
        val map = LinkedHashMap<String, T>()
        local.forEach { map[key(it)] = it }
        var added = 0
        incoming.forEach { i ->
            val l = map[key(i)]
            if (l == null) { map[key(i)] = i; added++ } else map[key(i)] = pick(l, i)
        }
        return map.values.toList() to added
    }

    fun merge(local: AppData, incoming: AppData): Pair<AppData, MergeStats> {
        var updated = 0; var kept = 0
        val (days, daysAdded) = union(local.days, incoming.days, { it.date }) { l, i ->
            if (i.updatedAt > l.updatedAt) { updated++; i } else { kept++; l }
        }
        val (stars, a1) = union(local.starExercises, incoming.starExercises, { it.id }) { l, i ->
            when { l.status != i.status -> if (i.status == "done") i else l; i.current > l.current -> i; else -> l }
        }
        val (exps, a2) = union(local.experiences, incoming.experiences, { it.id }) { l, i -> if (!l.completed && i.completed) i else l }
        val (ratings, a3) = union(local.dimRatings, incoming.dimRatings, { it.id }) { l, _ -> l }
        val (defs, a4) = union(local.commitmentDefs, incoming.commitmentDefs, { it.id }) { l, _ -> l }
        val (dims, a5) = union(local.dimensions, incoming.dimensions, { it.id }) { l, _ -> l }
        val ls = local.settings.firstOrNull()
        val last = listOfNotNull(ls?.lastBackupAt, incoming.settings.firstOrNull()?.lastBackupAt).maxOrNull()
        val settings = if (ls != null) listOf(ls.copy(lastBackupAt = last)) else incoming.settings
        return AppData(settings, defs, days.sortedBy { it.date }, stars, exps, dims, ratings) to
            MergeStats(daysAdded, updated, kept, a1 + a2 + a3 + a4 + a5)
    }
}
