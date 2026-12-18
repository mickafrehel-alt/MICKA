# analyste-donnees

Agent analyste de données conversationnel (Mistral Agents SDK). Charge un CSV depuis le Google Drive de l'utilisateur via le connecteur `google_drive_mcp`, puis répond aux questions avec des outils fixes (description de colonnes, filtres, agrégats par groupe), sans exécution de code arbitraire.

## Commandes

```bash
uv sync                                  # installer les dépendances
uv run pytest                            # tests
uv run --env-file .env python main.py    # run local (nécessite MISTRAL_API_KEY)
uv run --env-file .env agents chat       # chat local
mistral agents deploy                    # déploiement géré Mistral Cloud (depuis un commit poussé)
mistral agents chat analyste-donnees     # discuter avec l'agent déployé
```
