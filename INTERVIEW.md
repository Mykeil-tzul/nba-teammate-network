# Interview walkthrough


> “I wanted to know which duos gave me a reason to go look at film. I modeled the offense I’d expect given the other players, the opponent and the game context. Then I compared what happened with what the model expected. I held out whole games and gave pairs with limited minutes less influence on the rankings.”

| If asked | What to explain |
| --- | --- |
| Is +7.74 the pair’s causal effect? | No. It’s a shrunk residual for the situations they actually played in. It doesn’t isolate what would happen if a coach changed the rotation. |
| What about opponent strength? | The ridge model has flags for all five opposing players and the opponent team. That accounts for some context. It misses other factors such as score margin, rest and matchup assignments. |
| Why do you keep the games together? | Stints within the same game share rotations and opponents. Mixing them across folds would give the model information from the game it was evaluated on. |
| What would you improve? | Check that leaders persist across halves of the season and exposure thresholds. Add score margin, examine lineups with each player alone, and use film to understand the action behind the gap. |

**Make it yours.** Rerun with `--min-possessions 800 --min-games 20 --output local-output`, compare the Atlanta leaders, and pull two combinations whose ranks move. The initial implementation and documentation were prepared with AI assistance. In interviews, describe what you reran, checked, changed, and learned.
