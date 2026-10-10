# Observed position mapping

Generated from normalized source tables, including native Transfermarkt lineups and SkillCorner dynamic-event labels. Counts overlap across tables; they are not player counts. Missing and broad labels remain UNKNOWN. This taxonomy does not turn a generic profile role into a match-specific observation.

| Source | Original label | Normalized | Group | Side | Occurrences |
| --- | --- | --- | --- | --- | --- |
| skillcorner | AM | AM | midfield | centre | 631 |
| skillcorner | Attacking Midfield | AM | midfield | centre | 4 |
| skillcorner | CF | FORWARD | attack | centre | 536 |
| skillcorner | Center Forward | FORWARD | attack | centre | 4 |
| skillcorner | GK | GK | goalkeeper | centre | 140 |
| skillcorner | Goalkeeper | GK | goalkeeper | centre | 2 |
| skillcorner | LB | FB_WB | defence | left | 406 |
| skillcorner | LCB | CB | defence | left | 374 |
| skillcorner | LDM | DM | midfield | left | 502 |
| skillcorner | LW | WINGER | attack | left | 505 |
| skillcorner | Left Back | FB_WB | defence | left | 2 |
| skillcorner | Left Center Back | CB | defence | left | 2 |
| skillcorner | Left Defensive Midfield | DM | midfield | left | 3 |
| skillcorner | Left Winger | WINGER | attack | left | 4 |
| skillcorner | RB | FB_WB | defence | right | 422 |
| skillcorner | RCB | CB | defence | right | 411 |
| skillcorner | RDM | DM | midfield | right | 457 |
| skillcorner | RW | WINGER | attack | right | 531 |
| skillcorner | Right Back | FB_WB | defence | right | 2 |
| skillcorner | Right Center Back | CB | defence | right | 2 |
| skillcorner | Right Defensive Midfield | DM | midfield | right | 4 |
| skillcorner | Right Winger | WINGER | attack | right | 3 |
| skillcorner | Substitute | UNKNOWN | UNKNOWN | UNKNOWN | 4 |
| statsbomb | Center Attacking Midfield | AM | midfield | centre | 7659 |
| statsbomb | Center Back | CB | defence | centre | 5482 |
| statsbomb | Center Defensive Midfield | DM | midfield | centre | 10863 |
| statsbomb | Center Forward | FORWARD | attack | centre | 11489 |
| statsbomb | Goalkeeper | GK | goalkeeper | centre | 11011 |
| statsbomb | Left Attacking Midfield | AM | midfield | left | 1050 |
| statsbomb | Left Back | FB_WB | defence | left | 17699 |
| statsbomb | Left Center Back | CB | defence | left | 25017 |
| statsbomb | Left Center Forward | FORWARD | attack | left | 4882 |
| statsbomb | Left Center Midfield | CM | midfield | left | 9815 |
| statsbomb | Left Defensive Midfield | DM | midfield | left | 15036 |
| statsbomb | Left Midfield | WINGER | attack | left | 4105 |
| statsbomb | Left Wing | WINGER | attack | left | 12367 |
| statsbomb | Left Wing Back | FB_WB | defence | left | 5217 |
| statsbomb | (missing) | UNKNOWN | UNKNOWN | UNKNOWN | 1125 |
| statsbomb | Right Attacking Midfield | AM | midfield | right | 1017 |
| statsbomb | Right Back | FB_WB | defence | right | 17703 |
| statsbomb | Right Center Back | CB | defence | right | 24658 |
| statsbomb | Right Center Forward | FORWARD | attack | right | 4866 |
| statsbomb | Right Center Midfield | CM | midfield | right | 10122 |
| statsbomb | Right Defensive Midfield | DM | midfield | right | 14808 |
| statsbomb | Right Midfield | WINGER | attack | right | 4302 |
| statsbomb | Right Wing | WINGER | attack | right | 12426 |
| statsbomb | Right Wing Back | FB_WB | defence | right | 4852 |
| statsbomb | Substitute | UNKNOWN | UNKNOWN | UNKNOWN | 5 |
| transfermarkt | Attack | UNKNOWN | UNKNOWN | UNKNOWN | 286 |
| transfermarkt | Attacking Midfield | AM | midfield | centre | 29467 |
| transfermarkt | Central Midfield | CM | midfield | centre | 47693 |
| transfermarkt | Centre-Back | CB | defence | centre | 75256 |
| transfermarkt | Centre-Forward | FORWARD | attack | centre | 55168 |
| transfermarkt | Defender | UNKNOWN | UNKNOWN | UNKNOWN | 261 |
| transfermarkt | Defensive Midfield | DM | midfield | centre | 36840 |
| transfermarkt | Goalkeeper | GK | goalkeeper | centre | 42130 |
| transfermarkt | Left Midfield | WINGER | attack | left | 10522 |
| transfermarkt | Left Winger | WINGER | attack | left | 29667 |
| transfermarkt | Left-Back | FB_WB | defence | left | 28450 |
| transfermarkt | (missing) | UNKNOWN | UNKNOWN | UNKNOWN | 1378 |
| transfermarkt | Right Midfield | WINGER | attack | right | 10632 |
| transfermarkt | Right Winger | WINGER | attack | right | 29627 |
| transfermarkt | Right-Back | FB_WB | defence | right | 29960 |
| transfermarkt | Second Striker | FORWARD | attack | centre | 3511 |
| transfermarkt | Sweeper | UNKNOWN | UNKNOWN | UNKNOWN | 17 |
| transfermarkt | midfield | UNKNOWN | UNKNOWN | UNKNOWN | 546 |
| wyscout | Defender | UNKNOWN | UNKNOWN | UNKNOWN | 1767 |
| wyscout | Forward | UNKNOWN | UNKNOWN | UNKNOWN | 1135 |
| wyscout | Goalkeeper | GK | goalkeeper | centre | 555 |
| wyscout | Midfielder | UNKNOWN | UNKNOWN | UNKNOWN | 1936 |
| wyscout | (missing) | UNKNOWN | UNKNOWN | UNKNOWN | 101759 |

Full per-table lineage: `outputs/reports/position_mapping.csv`. Unavailable manual sources have no inspected labels. GK is retained, with initial outfield-model eligibility disabled.
