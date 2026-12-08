# MindDrive medium-space measurement and search results

The campaign collected 256 table processes across two independent blocks, plus 8 pilot processes. Collection cost was 23373.4 s. 256 table observations passed the registered numerical development gate.

| Method | First hit / replays | Median first-hit cost (s) | Final hit / replays | Distinct query traces |
|---|---:|---:|---:|---:|
| structure | 14/20 | 1424.2 | 13/20 | 20 |
| coordinate_forward | 10/20 | not reached | 10/20 | 16 |
| coordinate_reverse | 10/20 | not reached | 10/20 | 16 |
| random | 15/20 | 1771.9 | 12/20 | 20 |
| smac | 18/20 | 768.5 | 13/20 | 20 |
| no_factor | 13/20 | 2169.5 | 12/20 | 18 |
| no_correction | 14/20 | 1424.2 | 13/20 | 20 |
| no_cost | 14/20 | 631.0 | 11/20 | 20 |
| expert_recipe | 10/20 | not reached | 10/20 | 1 |

A hit means the retained candidate passes the other block’s gate and lies within 2% of that block’s best qualified configuration. The median includes non-hits as censored observations; successful-run conditional medians are saved separately in summary.json. Collection cost and replay query cost are separate accounts.

Each policy receives one measurement block. The other block is used only after the policy returns; directions are then swapped. Ten policy seeds per direction do not create additional measured process blocks.

Fresh-process confirmations: 12/12 executed; total collection plus confirmation cost 25131.764049414895 s. Stop: None.
