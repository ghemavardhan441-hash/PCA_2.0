# Prompt-only relabelling pilot

Unique prompts: 301; labelled by all 3 annotators: 287. Failed calls: {'openai:gpt-4.1-mini': 0, 'gemini:gemini-2.5-flash': 14, 'sarvam:deepseekv4.1-flash-1214': 0}.

| Type | Fleiss κ | Unanimous | Majority prevalence | Released-label prevalence | κ majority vs released |
|---|---|---|---|---|---|
| Functional | 0.334 | 67% | 0.808 | 0.728 | 0.331 |
| Parametric | 0.312 | 48% | 0.498 | 0.463 | 0.624 |
| Dependency | 0.178 | 40% | 0.39 | 0.324 | 0.177 |
| Contextual | 0.508 | 66% | 0.638 | 0.467 | 0.377 |

Mean Fleiss κ: **0.333** (0.41–0.60 moderate, 0.61–0.80 substantial).

Pairwise Cohen κ:
```
{
 "Functional": {
  "openai:gpt-4.1-mini vs gemini:gemini-2.5-flash": 0.313,
  "openai:gpt-4.1-mini vs sarvam:deepseekv4.1-flash-1214": 0.252,
  "gemini:gemini-2.5-flash vs sarvam:deepseekv4.1-flash-1214": 0.467
 },
 "Parametric": {
  "openai:gpt-4.1-mini vs gemini:gemini-2.5-flash": 0.184,
  "openai:gpt-4.1-mini vs sarvam:deepseekv4.1-flash-1214": 0.373,
  "gemini:gemini-2.5-flash vs sarvam:deepseekv4.1-flash-1214": 0.398
 },
 "Dependency": {
  "openai:gpt-4.1-mini vs gemini:gemini-2.5-flash": 0.355,
  "openai:gpt-4.1-mini vs sarvam:deepseekv4.1-flash-1214": 0.223,
  "gemini:gemini-2.5-flash vs sarvam:deepseekv4.1-flash-1214": 0.128
 },
 "Contextual": {
  "openai:gpt-4.1-mini vs gemini:gemini-2.5-flash": 0.631,
  "openai:gpt-4.1-mini vs sarvam:deepseekv4.1-flash-1214": 0.411,
  "gemini:gemini-2.5-flash vs sarvam:deepseekv4.1-flash-1214": 0.484
 }
}
```

Human audit sheets: human_audit_annotator_A.xlsx / _B.xlsx (100 prompts, blinded).
