## T1. Main comparison (test, mean ± std over seeds, %)

| task | enc | name | acc | f1_macro | f1_weighted | n |
|---|---|---|---|---|---|---|
| informative | mclip | img | 77.2 ± 0.1 | 76.1 ± 0.2 | 77.2 ± 0.2 | 5 |
| informative | mclip | txt | 75.7 ± 0.3 | 72.9 ± 0.3 | 74.9 ± 0.3 | 5 |
| informative | mpnet | txt | 73.5 ± 0.6 | 71.0 ± 0.7 | 73.0 ± 0.6 | 5 |
| informative | mclip | concat | 79.6 ± 0.6 | 78.3 ± 0.6 | 79.5 ± 0.6 | 5 |
| informative | mpnet | concat | 78.6 ± 0.8 | 77.2 ± 0.8 | 78.5 ± 0.8 | 5 |
| informative | mclip | concat+MD | 79.4 ± 0.3 | 77.9 ± 0.3 | 79.2 ± 0.3 | 5 |
| informative | mpnet | concat+MD | 78.5 ± 0.2 | 77.0 ± 0.2 | 78.3 ± 0.2 | 5 |
| informative | mclip | late | 79.3 ± 0.2 | 77.9 ± 0.1 | 79.2 ± 0.2 | 5 |
| informative | mpnet | late | 78.9 ± 0.4 | 77.7 ± 0.4 | 78.9 ± 0.3 | 5 |
| informative | mclip | late+MD | 78.8 ± 0.2 | 77.2 ± 0.3 | 78.6 ± 0.3 | 5 |
| informative | mpnet | late+MD | 78.0 ± 0.4 | 76.2 ± 0.5 | 77.7 ± 0.4 | 5 |
| informative | mclip | gated | 79.5 ± 0.3 | 78.3 ± 0.3 | 79.5 ± 0.3 | 5 |
| informative | mpnet | gated | 79.2 ± 0.3 | 78.0 ± 0.3 | 79.1 ± 0.3 | 5 |
| informative | mclip | gated+MD | 79.3 ± 0.3 | 77.9 ± 0.4 | 79.1 ± 0.3 | 5 |
| informative | mpnet | gated+MD | 78.3 ± 0.3 | 76.9 ± 0.3 | 78.1 ± 0.3 | 5 |
| humanitarian | mclip | img | 61.8 ± 0.2 | 53.7 ± 0.2 | 60.4 ± 0.2 | 5 |
| humanitarian | mclip | txt | 56.2 ± 0.4 | 50.8 ± 0.6 | 55.5 ± 0.5 | 5 |
| humanitarian | mpnet | txt | 56.1 ± 0.7 | 50.9 ± 1.0 | 55.6 ± 0.7 | 5 |
| humanitarian | mclip | concat | 62.0 ± 1.7 | 55.8 ± 1.4 | 61.4 ± 1.6 | 5 |
| humanitarian | mpnet | concat | 62.4 ± 1.0 | 56.9 ± 0.9 | 62.1 ± 0.9 | 5 |
| humanitarian | mclip | concat+MD | 62.8 ± 0.8 | 56.9 ± 0.8 | 62.1 ± 0.8 | 5 |
| humanitarian | mpnet | concat+MD | 63.3 ± 0.6 | 57.4 ± 0.6 | 62.8 ± 0.5 | 5 |
| humanitarian | mclip | late | 62.7 ± 0.4 | 56.3 ± 0.4 | 62.0 ± 0.3 | 5 |
| humanitarian | mpnet | late | 62.8 ± 0.4 | 57.1 ± 1.0 | 62.3 ± 0.4 | 5 |
| humanitarian | mclip | late+MD | 62.7 ± 0.6 | 55.4 ± 0.5 | 61.8 ± 0.6 | 5 |
| humanitarian | mpnet | late+MD | 63.0 ± 0.5 | 56.4 ± 0.4 | 62.1 ± 0.4 | 5 |
| humanitarian | mclip | gated | 62.3 ± 0.5 | 56.3 ± 0.4 | 61.8 ± 0.5 | 5 |
| humanitarian | mpnet | gated | 62.7 ± 0.9 | 57.2 ± 0.8 | 62.3 ± 0.8 | 5 |
| humanitarian | mclip | gated+MD | 62.6 ± 0.7 | 57.1 ± 0.6 | 62.2 ± 0.6 | 5 |
| humanitarian | mpnet | gated+MD | 63.0 ± 0.8 | 57.4 ± 0.9 | 62.6 ± 0.7 | 5 |
| damage | mclip | img | 70.3 ± 0.4 | 59.6 ± 0.8 | 69.0 ± 0.4 | 5 |
| damage | mclip | txt | 62.9 ± 0.9 | 47.5 ± 0.8 | 60.0 ± 0.4 | 5 |
| damage | mpnet | txt | 61.8 ± 1.0 | 45.5 ± 2.1 | 58.4 ± 0.8 | 5 |
| damage | mclip | concat | 69.1 ± 0.9 | 58.2 ± 1.3 | 67.9 ± 0.8 | 5 |
| damage | mpnet | concat | 69.4 ± 0.6 | 57.7 ± 0.6 | 67.8 ± 0.6 | 5 |
| damage | mclip | concat+MD | 69.1 ± 1.0 | 57.5 ± 0.6 | 67.8 ± 0.4 | 5 |
| damage | mpnet | concat+MD | 69.0 ± 0.9 | 56.3 ± 1.3 | 67.0 ± 0.7 | 5 |
| damage | mclip | late | 69.8 ± 0.4 | 58.8 ± 0.5 | 68.3 ± 0.4 | 5 |
| damage | mpnet | late | 70.1 ± 0.9 | 58.2 ± 1.6 | 68.2 ± 1.1 | 5 |
| damage | mclip | late+MD | 70.9 ± 0.8 | 58.3 ± 1.7 | 68.5 ± 1.0 | 5 |
| damage | mpnet | late+MD | 70.8 ± 0.4 | 58.2 ± 1.3 | 68.5 ± 0.5 | 5 |
| damage | mclip | gated | 69.6 ± 0.5 | 58.7 ± 0.4 | 68.3 ± 0.4 | 5 |
| damage | mpnet | gated | 68.7 ± 1.3 | 57.2 ± 1.6 | 67.2 ± 1.1 | 5 |
| damage | mclip | gated+MD | 70.3 ± 0.8 | 59.0 ± 1.3 | 68.7 ± 0.8 | 5 |
| damage | mpnet | gated+MD | 70.0 ± 0.5 | 57.9 ± 1.2 | 68.1 ± 0.8 | 5 |

## T2. Modality contribution (macro-F1 %, test-time masking; Shapley values in F1 points)

| task | enc | name | full | img_only | txt_only | phi_img | phi_txt | share_img | gain_vs_best_uni |
|---|---|---|---|---|---|---|---|---|---|
| informative | mclip | concat | 78.3 ± 0.6 | 76.4 ± 0.3 | 70.9 ± 0.6 | 25.9 | 20.4 | 56% | +2.2 |
| informative | mpnet | concat | 77.2 ± 0.8 | 76.2 ± 0.6 | 68.7 ± 1.7 | 25.4 | 17.9 | 59% | +1.1 |
| informative | mclip | concat+MD | 77.9 ± 0.3 | 76.2 ± 0.4 | 71.9 ± 0.7 | 22.1 | 17.8 | 55% | +1.8 |
| informative | mpnet | concat+MD | 77.0 ± 0.2 | 76.3 ± 0.2 | 69.8 ± 0.8 | 22.7 | 16.2 | 58% | +0.9 |
| informative | mclip | late | 77.9 ± 0.1 | 76.7 ± 0.2 | 70.8 ± 0.3 | 22.8 | 17.0 | 57% | +1.8 |
| informative | mpnet | late | 77.7 ± 0.4 | 76.0 ± 0.5 | 68.8 ± 1.4 | 23.4 | 16.2 | 59% | +1.6 |
| informative | mclip | late+MD | 77.2 ± 0.3 | 75.8 ± 0.4 | 72.0 ± 0.3 | 21.5 | 17.7 | 55% | +1.1 |
| informative | mpnet | late+MD | 76.2 ± 0.5 | 75.3 ± 0.4 | 70.1 ± 0.5 | 21.7 | 16.5 | 57% | +0.1 |
| informative | mclip | gated | 78.3 ± 0.3 | 76.8 ± 0.4 | 70.6 ± 0.6 | 23.2 | 17.1 | 58% | +2.2 |
| informative | mpnet | gated | 78.0 ± 0.3 | 76.0 ± 0.6 | 69.5 ± 0.8 | 23.2 | 16.7 | 58% | +1.9 |
| informative | mclip | gated+MD | 77.9 ± 0.4 | 76.1 ± 0.6 | 71.9 ± 0.8 | 22.1 | 17.8 | 55% | +1.8 |
| informative | mpnet | gated+MD | 76.9 ± 0.3 | 76.0 ± 0.6 | 69.1 ± 1.0 | 22.8 | 16.0 | 59% | +0.8 |
| humanitarian | mclip | concat | 55.8 ± 1.4 | 51.7 ± 1.2 | 48.4 ± 0.7 | 24.9 | 21.6 | 54% | +2.0 |
| humanitarian | mpnet | concat | 56.9 ± 0.9 | 51.9 ± 0.8 | 49.3 ± 1.1 | 25.7 | 23.0 | 53% | +3.1 |
| humanitarian | mclip | concat+MD | 56.9 ± 0.8 | 52.4 ± 0.6 | 50.3 ± 0.6 | 24.0 | 21.9 | 52% | +3.2 |
| humanitarian | mpnet | concat+MD | 57.4 ± 0.6 | 52.5 ± 0.8 | 50.4 ± 0.7 | 24.3 | 22.2 | 52% | +3.7 |
| humanitarian | mclip | late | 56.3 ± 0.4 | 52.3 ± 0.2 | 48.9 ± 1.4 | 28.8 | 25.3 | 53% | +2.5 |
| humanitarian | mpnet | late | 57.1 ± 1.0 | 51.5 ± 1.3 | 49.6 ± 0.7 | 28.4 | 26.5 | 52% | +3.4 |
| humanitarian | mclip | late+MD | 55.4 ± 0.5 | 53.5 ± 1.0 | 50.0 ± 0.8 | 28.4 | 24.8 | 53% | +1.7 |
| humanitarian | mpnet | late+MD | 56.4 ± 0.4 | 53.7 ± 0.4 | 50.4 ± 0.5 | 28.7 | 25.5 | 53% | +2.7 |
| humanitarian | mclip | gated | 56.3 ± 0.4 | 52.0 ± 0.5 | 47.3 ± 0.7 | 25.0 | 20.3 | 55% | +2.6 |
| humanitarian | mpnet | gated | 57.2 ± 0.8 | 52.4 ± 0.6 | 49.4 ± 0.5 | 24.6 | 21.6 | 53% | +3.4 |
| humanitarian | mclip | gated+MD | 57.1 ± 0.6 | 52.7 ± 0.8 | 49.1 ± 0.7 | 24.8 | 21.2 | 54% | +3.3 |
| humanitarian | mpnet | gated+MD | 57.4 ± 0.9 | 52.4 ± 1.0 | 50.4 ± 0.8 | 24.2 | 22.2 | 52% | +3.7 |
| damage | mclip | concat | 58.2 ± 1.3 | 58.6 ± 1.1 | 38.3 ± 2.3 | 27.7 | 7.4 | 79% | -1.4 |
| damage | mpnet | concat | 57.7 ± 0.6 | 56.7 ± 0.8 | 37.1 ± 1.4 | 25.8 | 6.2 | 80% | -1.9 |
| damage | mclip | concat+MD | 57.5 ± 0.6 | 58.8 ± 2.1 | 45.2 ± 1.2 | 22.7 | 9.1 | 71% | -2.1 |
| damage | mpnet | concat+MD | 56.3 ± 1.3 | 58.1 ± 0.4 | 43.8 ± 2.2 | 22.4 | 8.1 | 73% | -3.4 |
| damage | mclip | late | 58.8 ± 0.5 | 57.4 ± 1.6 | 40.3 ± 2.4 | 34.0 | 16.9 | 67% | -0.8 |
| damage | mpnet | late | 58.2 ± 1.6 | 56.7 ± 1.2 | 40.0 ± 1.7 | 33.5 | 16.8 | 67% | -1.4 |
| damage | mclip | late+MD | 58.3 ± 1.7 | 58.9 ± 0.8 | 43.9 ± 1.8 | 32.7 | 17.7 | 65% | -1.4 |
| damage | mpnet | late+MD | 58.2 ± 1.3 | 59.2 ± 0.7 | 45.0 ± 1.5 | 32.3 | 18.0 | 64% | -1.4 |
| damage | mclip | gated | 58.7 ± 0.4 | 58.2 ± 1.0 | 37.7 ± 1.7 | 26.8 | 6.2 | 81% | -1.0 |
| damage | mpnet | gated | 57.2 ± 1.6 | 58.2 ± 0.7 | 37.8 ± 1.1 | 25.9 | 5.6 | 82% | -2.4 |
| damage | mclip | gated+MD | 59.0 ± 1.3 | 57.4 ± 0.6 | 41.3 ± 2.1 | 24.7 | 8.6 | 74% | -0.7 |
| damage | mpnet | gated+MD | 57.9 ± 1.2 | 58.9 ± 0.4 | 41.3 ± 1.8 | 24.9 | 7.3 | 77% | -1.8 |

## T3. Robustness (mclip, macro-F1 %, mean over seeds). `txt_only` = image missing for all samples, `img_only` = text missing for all.

| task | name | full | miss_txt@0.5 | txt_only | miss_img@0.5 | img_only | noise_txt@1.0 | noise_img@1.0 |
|---|---|---|---|---|---|---|---|---|
| damage | concat | 58.2 | 58.3 | 38.3 | 48.1 | 58.6 | 56.6 | 57.1 |
| damage | concat+MD | 57.5 | 58.8 | 45.2 | 52.9 | 58.8 | 57.2 | 57.0 |
| damage | gated | 58.7 | 58.5 | 37.7 | 48.1 | 58.2 | 57.8 | 58.1 |
| damage | gated+MD | 59.0 | 59.0 | 41.3 | 51.1 | 57.4 | 59.6 | 58.2 |
| damage | late | 58.8 | 57.7 | 40.3 | 49.0 | 57.4 | 57.6 | 58.0 |
| damage | late+MD | 58.3 | 59.7 | 43.9 | 51.8 | 58.9 | 56.1 | 55.8 |
| humanitarian | concat | 55.8 | 54.0 | 48.4 | 53.4 | 51.7 | 54.5 | 54.2 |
| humanitarian | concat+MD | 56.9 | 54.6 | 50.3 | 54.6 | 52.4 | 54.8 | 54.2 |
| humanitarian | gated | 56.3 | 54.2 | 47.3 | 53.3 | 52.0 | 55.4 | 55.3 |
| humanitarian | gated+MD | 57.1 | 55.3 | 49.1 | 53.9 | 52.7 | 55.7 | 56.0 |
| humanitarian | late | 56.3 | 54.0 | 48.9 | 53.6 | 52.3 | 54.7 | 55.0 |
| humanitarian | late+MD | 55.4 | 54.4 | 50.0 | 53.4 | 53.5 | 52.8 | 52.4 |
| informative | concat | 78.3 | 77.5 | 70.9 | 74.7 | 76.4 | 77.8 | 77.5 |
| informative | concat+MD | 77.9 | 77.0 | 71.9 | 75.1 | 76.2 | 76.7 | 76.9 |
| informative | gated | 78.3 | 77.5 | 70.6 | 74.6 | 76.8 | 78.5 | 77.9 |
| informative | gated+MD | 77.9 | 76.8 | 71.9 | 75.3 | 76.1 | 77.4 | 77.4 |
| informative | late | 77.9 | 77.1 | 70.8 | 74.4 | 76.7 | 77.5 | 77.4 |
| informative | late+MD | 77.2 | 76.5 | 72.0 | 74.7 | 75.8 | 76.2 | 76.1 |

## T4. Turkish (machine-translated tweets), macro-F1 %

| task | enc | name | en→en | en→tr | tr→tr |
|---|---|---|---|---|---|
| damage | mclip | concat | 58.2 ± 1.3 | 59.5 ± 1.3 | 57.9 ± 1.2 |
| damage | mclip | concat+MD | 57.5 ± 0.6 | 59.0 ± 1.1 | 58.0 ± 2.1 |
| damage | mclip | gated | 58.7 ± 0.4 | 59.7 ± 0.9 | 59.0 ± 1.0 |
| damage | mclip | gated+MD | 59.0 ± 1.3 | 59.5 ± 1.3 | 58.7 ± 2.1 |
| damage | mclip | late | 58.8 ± 0.5 | 59.7 ± 0.5 | 59.1 ± 0.6 |
| damage | mclip | late+MD | 58.3 ± 1.7 | 60.0 ± 1.2 | 58.5 ± 1.6 |
| damage | mclip | txt | 47.5 ± 0.8 | 46.3 ± 1.0 | 44.4 ± 0.8 |
| damage | mpnet | concat | 57.7 ± 0.6 | 57.7 ± 1.0 | 57.4 ± 0.8 |
| damage | mpnet | concat+MD | 56.3 ± 1.3 | 55.7 ± 1.3 | 58.8 ± 1.9 |
| damage | mpnet | gated | 57.2 ± 1.6 | 57.5 ± 0.9 | 57.9 ± 0.6 |
| damage | mpnet | gated+MD | 57.9 ± 1.2 | 57.5 ± 1.3 | 58.4 ± 1.7 |
| damage | mpnet | late | 58.2 ± 1.6 | 58.4 ± 0.9 | 59.1 ± 1.2 |
| damage | mpnet | late+MD | 58.2 ± 1.3 | 57.8 ± 0.5 | 58.3 ± 1.2 |
| damage | mpnet | txt | 45.5 ± 2.1 | 44.1 ± 1.9 | 44.6 ± 1.7 |
| humanitarian | mclip | concat | 55.8 ± 1.4 | 54.3 ± 1.4 | 55.5 ± 0.8 |
| humanitarian | mclip | concat+MD | 56.9 ± 0.8 | 54.4 ± 0.6 | 54.8 ± 0.3 |
| humanitarian | mclip | gated | 56.3 ± 0.4 | 54.2 ± 0.5 | 54.9 ± 0.5 |
| humanitarian | mclip | gated+MD | 57.1 ± 0.6 | 54.9 ± 0.5 | 54.5 ± 0.8 |
| humanitarian | mclip | late | 56.3 ± 0.4 | 54.5 ± 0.8 | 55.0 ± 0.8 |
| humanitarian | mclip | late+MD | 55.4 ± 0.5 | 53.6 ± 0.8 | 53.2 ± 0.7 |
| humanitarian | mclip | txt | 50.8 ± 0.6 | 46.0 ± 0.9 | 46.6 ± 0.4 |
| humanitarian | mpnet | concat | 56.9 ± 0.9 | 55.3 ± 1.1 | 56.6 ± 0.5 |
| humanitarian | mpnet | concat+MD | 57.4 ± 0.6 | 56.1 ± 0.7 | 57.3 ± 0.3 |
| humanitarian | mpnet | gated | 57.2 ± 0.8 | 55.5 ± 0.5 | 56.8 ± 0.3 |
| humanitarian | mpnet | gated+MD | 57.4 ± 0.9 | 55.7 ± 1.4 | 56.9 ± 0.4 |
| humanitarian | mpnet | late | 57.1 ± 1.0 | 55.6 ± 0.7 | 56.1 ± 1.1 |
| humanitarian | mpnet | late+MD | 56.4 ± 0.4 | 55.1 ± 0.3 | 55.2 ± 0.8 |
| humanitarian | mpnet | txt | 50.9 ± 1.0 | 48.6 ± 0.6 | 49.8 ± 0.7 |
| informative | mclip | concat | 78.3 ± 0.6 | 78.2 ± 0.2 | 77.7 ± 0.6 |
| informative | mclip | concat+MD | 77.9 ± 0.3 | 77.8 ± 0.5 | 76.8 ± 0.6 |
| informative | mclip | gated | 78.3 ± 0.3 | 78.6 ± 0.2 | 78.2 ± 0.6 |
| informative | mclip | gated+MD | 77.9 ± 0.4 | 78.0 ± 0.5 | 77.2 ± 0.3 |
| informative | mclip | late | 77.9 ± 0.1 | 78.2 ± 0.3 | 77.6 ± 0.4 |
| informative | mclip | late+MD | 77.2 ± 0.3 | 77.1 ± 0.4 | 76.7 ± 0.4 |
| informative | mclip | txt | 72.9 ± 0.3 | 70.4 ± 0.4 | 69.8 ± 0.5 |
| informative | mpnet | concat | 77.2 ± 0.8 | 77.2 ± 0.7 | 77.9 ± 0.4 |
| informative | mpnet | concat+MD | 77.0 ± 0.2 | 76.7 ± 0.2 | 77.0 ± 0.6 |
| informative | mpnet | gated | 78.0 ± 0.3 | 77.6 ± 0.6 | 77.8 ± 0.3 |
| informative | mpnet | gated+MD | 76.9 ± 0.3 | 76.8 ± 0.5 | 77.3 ± 0.2 |
| informative | mpnet | late | 77.7 ± 0.4 | 77.5 ± 0.3 | 77.8 ± 0.3 |
| informative | mpnet | late+MD | 76.2 ± 0.5 | 76.3 ± 0.8 | 76.1 ± 0.7 |
| informative | mpnet | txt | 71.0 ± 0.7 | 69.6 ± 0.8 | 69.4 ± 0.8 |

## T5. Earthquake generalisation, macro-F1 % (unseen = both earthquakes removed from training)

| task | enc | name | seen_quake_test | unseen_iraq_iran_earthquake | unseen_mexico_earthquake | unseen_quake | unseen_quake_test |
|---|---|---|---|---|---|---|---|
| damage | mclip | concat | 29.9 ± 0.3 | 46.3 ± 6.6 | 39.0 ± 5.0 | 41.7 ± 5.3 | 43.6 ± 3.7 |
| damage | mclip | concat+MD | 30.2 ± 0.2 | 53.1 ± 6.8 | 38.5 ± 3.4 | 45.1 ± 4.1 | 40.6 ± 6.9 |
| damage | mclip | gated | 29.9 ± 0.3 | 52.9 ± 3.0 | 41.2 ± 4.9 | 46.4 ± 3.2 | 45.4 ± 2.4 |
| damage | mclip | gated+MD | 30.4 ± 0.2 | 52.0 ± 7.7 | 41.8 ± 7.4 | 46.6 ± 5.4 | 39.2 ± 5.8 |
| damage | mclip | img | 38.8 ± 1.1 | 55.2 ± 3.8 | 50.9 ± 2.5 | 53.1 ± 1.8 | 45.4 ± 1.9 |
| damage | mclip | late | 30.1 ± 0.2 | 50.6 ± 5.2 | 44.0 ± 6.5 | 46.9 ± 4.0 | 44.6 ± 5.8 |
| damage | mclip | late+MD | 30.5 ± 0.0 | 39.1 ± 9.1 | 38.8 ± 2.1 | 38.8 ± 3.6 | 37.7 ± 7.7 |
| damage | mclip | txt | 30.4 ± 0.2 | 29.3 ± 2.0 | 31.6 ± 1.2 | 31.2 ± 1.4 | 31.1 ± 2.3 |
| damage | mpnet | concat | 29.9 ± 0.5 | 46.7 ± 5.6 | 39.5 ± 3.1 | 42.9 ± 2.5 | 40.5 ± 2.0 |
| damage | mpnet | concat+MD | 31.7 ± 3.5 | 50.1 ± 6.4 | 47.4 ± 5.6 | 48.5 ± 5.7 | 44.5 ± 2.8 |
| damage | mpnet | gated | 30.3 ± 0.4 | 50.0 ± 2.4 | 42.2 ± 3.8 | 45.2 ± 2.7 | 42.0 ± 2.6 |
| damage | mpnet | gated+MD | 30.3 ± 0.2 | 49.4 ± 4.1 | 38.7 ± 1.8 | 43.6 ± 1.7 | 35.5 ± 5.4 |
| damage | mpnet | late | 30.3 ± 0.2 | 54.4 ± 3.6 | 42.6 ± 1.7 | 47.5 ± 1.8 | 43.7 ± 1.7 |
| damage | mpnet | late+MD | 32.3 ± 4.0 | 55.8 ± 5.4 | 43.6 ± 5.2 | 48.5 ± 3.3 | 44.5 ± 5.7 |
| damage | mpnet | txt | 29.9 ± 0.7 | 28.2 ± 3.2 | 32.8 ± 1.4 | 30.7 ± 1.9 | 33.4 ± 3.0 |
| humanitarian | mclip | concat | 54.9 ± 1.8 | 57.8 ± 1.5 | 48.4 ± 0.5 | 51.7 ± 0.5 | 46.7 ± 1.6 |
| humanitarian | mclip | concat+MD | 56.4 ± 1.1 | 57.2 ± 1.2 | 49.4 ± 1.0 | 52.0 ± 0.9 | 48.8 ± 1.2 |
| humanitarian | mclip | gated | 56.5 ± 1.2 | 57.4 ± 0.7 | 49.3 ± 0.7 | 52.3 ± 0.7 | 50.3 ± 2.8 |
| humanitarian | mclip | gated+MD | 55.4 ± 1.4 | 57.5 ± 1.3 | 49.4 ± 1.0 | 52.2 ± 0.6 | 49.1 ± 1.7 |
| humanitarian | mclip | img | 52.6 ± 1.1 | 50.1 ± 1.1 | 44.7 ± 0.8 | 47.7 ± 1.0 | 49.9 ± 0.6 |
| humanitarian | mclip | late | 55.2 ± 1.5 | 58.9 ± 0.7 | 50.1 ± 0.7 | 53.2 ± 0.7 | 48.2 ± 1.8 |
| humanitarian | mclip | late+MD | 56.8 ± 1.5 | 56.1 ± 2.0 | 51.0 ± 1.1 | 52.9 ± 1.2 | 51.7 ± 2.4 |
| humanitarian | mclip | txt | 47.5 ± 2.5 | 43.7 ± 3.5 | 43.0 ± 3.3 | 43.1 ± 3.4 | 40.5 ± 3.2 |
| humanitarian | mpnet | concat | 56.3 ± 2.1 | 54.2 ± 1.3 | 49.8 ± 1.0 | 51.5 ± 0.8 | 51.6 ± 0.6 |
| humanitarian | mpnet | concat+MD | 58.2 ± 0.6 | 55.5 ± 2.2 | 49.9 ± 0.6 | 52.2 ± 0.7 | 53.1 ± 1.3 |
| humanitarian | mpnet | gated | 57.9 ± 0.9 | 56.0 ± 1.0 | 50.3 ± 1.1 | 52.6 ± 1.1 | 50.3 ± 3.5 |
| humanitarian | mpnet | gated+MD | 60.2 ± 1.5 | 57.1 ± 1.0 | 50.6 ± 0.6 | 53.2 ± 0.4 | 52.3 ± 1.6 |
| humanitarian | mpnet | late | 57.1 ± 3.0 | 56.7 ± 1.0 | 50.6 ± 1.0 | 53.1 ± 0.8 | 52.9 ± 0.7 |
| humanitarian | mpnet | late+MD | 57.6 ± 1.8 | 52.9 ± 4.5 | 49.1 ± 1.6 | 50.7 ± 2.5 | 50.5 ± 3.2 |
| humanitarian | mpnet | txt | 48.2 ± 2.7 | 46.1 ± 2.2 | 43.7 ± 1.1 | 44.5 ± 1.4 | 43.4 ± 2.2 |
| informative | mclip | concat | 81.4 ± 1.0 | 75.3 ± 1.0 | 76.6 ± 1.4 | 76.2 ± 1.2 | 78.7 ± 2.4 |
| informative | mclip | concat+MD | 80.9 ± 0.8 | 77.5 ± 0.9 | 76.9 ± 0.5 | 77.1 ± 0.6 | 79.2 ± 0.9 |
| informative | mclip | gated | 81.4 ± 1.8 | 75.6 ± 1.0 | 77.9 ± 0.4 | 77.2 ± 0.5 | 80.4 ± 1.7 |
| informative | mclip | gated+MD | 81.1 ± 1.4 | 76.6 ± 1.7 | 77.4 ± 0.6 | 77.2 ± 0.9 | 79.2 ± 1.5 |
| informative | mclip | img | 80.0 ± 1.5 | 75.2 ± 1.4 | 75.6 ± 0.6 | 75.5 ± 0.8 | 79.8 ± 0.5 |
| informative | mclip | late | 80.0 ± 1.1 | 75.0 ± 0.6 | 76.7 ± 1.1 | 76.2 ± 0.8 | 79.5 ± 1.3 |
| informative | mclip | late+MD | 79.1 ± 1.7 | 75.5 ± 1.6 | 76.2 ± 0.9 | 76.1 ± 0.6 | 76.1 ± 1.0 |
| informative | mclip | txt | 66.3 ± 3.7 | 58.4 ± 6.2 | 65.9 ± 1.4 | 64.4 ± 2.3 | 65.2 ± 1.1 |
| informative | mpnet | concat | 79.2 ± 3.0 | 76.0 ± 1.0 | 76.7 ± 0.9 | 76.5 ± 0.8 | 80.6 ± 1.2 |
| informative | mpnet | concat+MD | 78.5 ± 3.3 | 77.3 ± 1.2 | 77.1 ± 0.9 | 77.2 ± 0.9 | 79.8 ± 2.4 |
| informative | mpnet | gated | 80.6 ± 1.8 | 75.6 ± 1.3 | 76.5 ± 0.5 | 76.3 ± 0.7 | 78.8 ± 1.2 |
| informative | mpnet | gated+MD | 78.0 ± 1.0 | 75.4 ± 1.2 | 77.1 ± 0.7 | 76.7 ± 0.5 | 79.8 ± 2.3 |
| informative | mpnet | late | 80.6 ± 1.4 | 76.0 ± 1.5 | 77.5 ± 0.5 | 77.1 ± 0.6 | 81.0 ± 0.8 |
| informative | mpnet | late+MD | 75.0 ± 2.1 | 75.9 ± 1.7 | 76.9 ± 0.6 | 76.7 ± 0.3 | 79.6 ± 1.6 |
| informative | mpnet | txt | 63.3 ± 3.6 | 57.1 ± 4.7 | 64.0 ± 2.6 | 62.6 ± 2.8 | 60.5 ± 3.5 |
