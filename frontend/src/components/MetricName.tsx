import { InfoTip } from './ui'
import { METRIC_HELP, metricLabel, metricTechnical } from '../lib/format'

/** A metric's plain name, with an ⓘ that explains it and gives its technical name. */
export function MetricName({ metric }: { metric: string }) {
  const label = metricLabel(metric)
  return (
    <span className="inline-flex items-center gap-1">
      {label}
      <InfoTip label={`What “${label}” means`}>
        {METRIC_HELP[metric] ?? label}
        <span className="mt-1 block opacity-80">Technical name: {metricTechnical(metric)}</span>
      </InfoTip>
    </span>
  )
}
