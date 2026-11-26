# How an MBTSA cycle works

In a moving-bed temperature swing adsorption (MBTSA) unit, the adsorbent moves down a
column divided into zones while gas crosses each zone, and the solid leaving the last zone
is lifted back to the top. The figure shows the five zones and the streams between them.

![Zones and streams of the MBTSA cycle](../assets/mbtsa_cycle.png){ width="460" }

## Zones

Each zone has one role in the cycle, set by the temperature of its exchanger and by where
its gas comes from and goes to:

| Zone | What happens | Gas |
|---|---|---|
| Adsorption | The flue gas flows countercurrent to the sorbent, which adsorbs CO₂ at low temperature, where its capacity is high | The feed with the recycle enters, the CO₂-lean gas leaves to the atmosphere |
| Preheating | The loaded sorbent is heated by water that recovered heat in the precooling, which lowers the heat demand of the desorption | The gas released by the sorbent is recycled to the feed, so its CO₂ is not lost |
| Desorption | Hot water raises the sorbent to the regeneration temperature, where the CO₂ desorbs | The CO₂ product leaves |
| Precooling | The regenerated sorbent, still hot, heats the closed water loop that feeds the preheating | The gas from the cooling is recycled to the feed |
| Cooling | Cold water brings the sorbent back to the adsorption temperature before it returns to the top | A purge of lean gas enters and goes on to the precooling |

## Steady state

pyMBTSA reaches the steady state of the unit in two levels:

- **Each zone, isolated:** with its inlets fixed, the zone is integrated in time until its
  profiles along the height stop changing. This time is a numerical relaxation, not the
  operating time of the unit.
- **The cycle:** the zones are run in order, pass after pass, each with the outlets of the
  others, until the streams between them stop changing. This is the cyclic steady state.

## References

- Mondino, G. et al. (2022). Evaluation of MBTSA technology for CO₂ capture from waste-to-energy plants. International Journal of Greenhouse Gas Control 118, 103685. <https://doi.org/10.1016/j.ijggc.2022.103685>
