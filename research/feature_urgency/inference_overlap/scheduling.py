"""Small CPU-only scheduling rules and observation-window metrics."""


def joint_end(start, ends):
    return max(ends) - start


def publish(current, candidate, now):
    if candidate['release_ms'] > now:
        raise ValueError('future observation')
    if current is None or candidate['uid'] > current['uid']:
        return candidate
    return current


def cache_at(versions, now):
    eligible = [v for v in versions if v['completed_ms'] <= now]
    return max(eligible, key=lambda v: v['uid']) if eligible else None


def freshness(publications, window_ms):
    last, cursor, area, peak, covered = None, 0.0, 0.0, 0.0, 0.0
    for row in sorted(publications, key=lambda r: r['published_ms']) + [dict(published_ms=window_ms)]:
        end = min(row['published_ms'], window_ms)
        if end < cursor:
            continue
        if last is not None:
            dt = end - cursor
            age_start = cursor - last['release_ms']
            area += age_start * dt + dt * dt / 2
            peak = max(peak, end - last['release_ms'])
            covered += dt
        cursor = end
        if end >= window_ms:
            break
        last = publish(last, row, end)
    return dict(area_ms2=area, mean_age_ms=area/covered if covered else None,
                max_age_ms=peak if covered else None, covered_ms=covered,
                no_plan_ms=window_ms-covered)
