# Methodology

The research asks whether observed technical, spatial and tactical performance can inform estimates of suitability for positions other than those a player usually occupies. Week 9 adds supervised classification of the observed dominant match position using player-separated evaluation. This is a proxy research task; it does not validate positional suitability or equate positional experience with adaptability. See the [Week 9 methodology and results](../outputs/reports/week9/technical_report.md).

## Unit of observation and labels

The player-match is the initial analytical unit because both behaviour and role depend on the opponent, team system and match. A career-level average would obscure this variation. Source, match and player identifiers jointly define the key; provider IDs are never interchangeable.

An explicit taxonomy reduces inconsistent names to GK, CB, FB_WB, DM, CM, AM, WINGER and FORWARD. Group and side remain separate fields. Original labels and IDs survive normalization. Unknown, absent and overly broad labels remain UNKNOWN. Grouping full-backs with wing-backs and wide midfielders with wingers is a research simplification, not a claim that their tactical duties coincide.

Match-specific evidence is preferred to a generic profile. StatsBomb event chronology provides Starting XI, substitutions, dismissals, temporary departures/returns, tactical lineups and per-event positions. The adapter maintains active-player states and closes/opens intervals only at observed events. A replacement's position is taken from a matching explicit lineup substitution record at the same provider clock/period; otherwise it is UNKNOWN until observed. It is never inherited simply from the outgoing player. Original lineup intervals are separately retained because some run backwards across periods.

Within a player-match, the label is the position with the greatest observed duration. A tie is UNKNOWN, and the share of time at the dominant position is recorded. The initial model-eligibility filter requires at least 30 minutes, at least 80% in a dominant known match position, and an outfield role. All other rows remain available. A separate player-match-position table assigns events to their chronological intervals, supporting player-position profiles without attributing an entire mixed-role match to one position.

## Playing time and aggregation

StatsBomb timestamps reset each period. Elapsed playing time is the sum of observed previous period durations plus the current period clock. Half End events establish period lengths, including stoppage time and extra time. Breaks and shootouts are excluded. Player Off/On events interrupt measured exposure. Substitutions and dismissals end exposure at their observed time. This choice estimates recorded time on the pitch, including stoppages, rather than ball-in-play time or conventionally capped appearance minutes.

For an observed count c and positive observed exposure m, the rate is 90c/m. Missing or nonpositive exposure gives a missing rate. No universal 90-minute denominator is assumed. Profile rates use sums of counts divided by sums of exposure. Missing component counts propagate to aggregate totals. Spatial summaries are explicitly named means of match-position summaries; they are not misrepresented as pooled medians or event-weighted means.

The Wyscout release provides broad profile roles and integer substitution minutes but does not establish sufficiently precise period endpoints for this implementation's elapsed-time convention. Its exact minutes and eight-class match labels are therefore unavailable. These rows support event comparison, with null rates and no initial supervised eligibility. Transfermarkt reported appearance minutes remain metadata; a starting position does not establish that the entire appearance was played there.

## Source roles and comparability

Event datasets provide a larger and more direct record of player actions than the available tracking samples. StatsBomb is the initial labelled source, and Wyscout is a secondary provider with its own adapter and feature semantics. Their normalized event tables remain separate. A source-qualified research table presents supported measurements with explicit unavailable values; sharing a column name does not establish measurement equivalence. Future models should initially use one source, or validate harmonization separately before pooling.

Tracking can later contribute off-ball movement, pitch occupation and physical behaviour. SkillCorner and Metrica are currently isolated extensions. SkillCorner's detected observations are separated from its extrapolated raw coordinates; this project never inserts trajectories for unseen players. Metrica provides real anonymized sample identities, which remain anonymized and match-local. StatsBomb 360 is sparse event-context information, not continuous tracking. PFF is optional and needs lawful manual access.

FIFA attributes are game ratings, not observed match performance. Market valuations describe an economic variable and must not be interpreted as positional ability. These sources remain auxiliary. Last Row explicitly warns of incomplete player coverage and insufficient research accuracy, so a hard allowlist excludes it from research outputs.

## Features and leakage control

Feature definitions are deliberately modest: provider-coded action counts, completion, supported shot information, directional passing, carrying where recorded, defensive events, and location summaries. Coordinates undergo only documented linear unit conversion: StatsBomb 120×80 to 100×100, Wyscout already 100×100. Coordinates outside bounds are retained for audit and excluded from valid-location summaries. No pitch dimensions are invented to produce metre distances. Final-third and penalty-area measurements are explicitly operational normalized zones.

Identifiers, labels, eligibility flags and auxiliary metadata are kept outside the PERFORMANCE_FEATURES allowlist. Position labels, FIFA listed positions and Transfermarkt positions cannot enter a future model as trivial predictors of its target. No imputation, scaling, supervised feature selection or training is fitted at this stage. Any such transformation must later be fitted only on training folds. Player-level grouping across splits, time-aware evaluation and independent handling of repeated matches will be necessary.

## Identity and evidence for validation

Every player is initially identified within a provider namespace. Exact normalized-name candidates across providers are reported for review, with available dates of birth, but no automatic cross-source merges are accepted in this release. This conservative choice sacrifices matching coverage rather than risking mistaken identities. A verified external ID or reviewed multi-field evidence is needed for later merges.

Positional history uses actual observed interval minutes to define a primary role and positive-duration observations to list alternatives. Very brief intervals can create a multi-position flag and must later be filtered or analysed for sensitivity. Playing several positions may support external validation of compatibility predictions, but does not establish that those performances were effective.

## Bias and reproducibility

Tournament selection, men's football coverage, role conventions, event annotation, camera visibility and playing-time opportunities all constrain generalization. Spatial features may reveal team tactics as much as individual skill. Position assignments are observational labels, not counterfactual evidence of how a player would perform elsewhere. Source errors are preserved and diagnosed.

Untouched originals, checksums, pinned revisions, explicit configuration, source-qualified record IDs, code version, dependency versions and deterministic transformations document the chain of evidence. Download failures remain visible. Technical test fixtures are isolated under tests and cannot enter ingestion. The resulting evidence supports later research design; it does not prove positional adaptability.
