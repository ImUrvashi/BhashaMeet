export const meta = {
  name: 'context-mt-judge',
  description: 'Blind 3-judge panel: meeting-context vs utterance-level translation faithfulness (hi/kn)',
  phases: [{ title: 'Judge', detail: '12 batches x 3 independent blinded judges' }],
}

const DIR = args.dir
const CATS = ['pronoun_or_person', 'agent_or_role', 'hedge_or_modality', 'negation', 'number_or_date',
  'named_entity', 'omission', 'addition_or_hallucination', 'other_meaning', 'style_only']

const SCHEMA = {
  type: 'object',
  properties: {
    judgments: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          id: { type: 'string' },
          better: { type: 'string', enum: ['A', 'B', 'tie'] },
          difference_type: { type: 'array', items: { type: 'string', enum: CATS } },
          meaning_differs: { type: 'boolean' },
          note: { type: 'string' },
        },
        required: ['id', 'better', 'difference_type', 'meaning_differs', 'note'],
      },
    },
  },
  required: ['judgments'],
}

const prompt = (file) => `You are an expert Hindi/Kannada-English translator acting as a careful, impartial judge.

Read the JSON file ${file} (use the Read tool). It holds 10 items from real multi-party meetings. Each item has:
- previous_turns: up to 4 earlier turns (speaker-tagged S1, S2, ...) for context
- current_turn: the turn being translated (speaker tag + Hindi or Kannada text, may be code-mixed with English)
- translation_A and translation_B: two English translations of ONLY the current turn

For EACH item decide which translation is more FAITHFUL to the meaning of the current turn, using the previous turns only to resolve references (who "he/she/they/we/us" is, who did what to whom, what "it" refers to).

Judge meaning, not fluency. Check specifically:
- pronoun_or_person: is the person/pronoun reference right (I/we/us/him/they...)?
- agent_or_role: who does what to whom (subject/object reversal)
- hedge_or_modality: maybe/might/probably/try/can/will/must kept at the right strength
- negation: negation kept, not added or dropped
- number_or_date, named_entity: kept correctly
- omission: content from the source missing; addition_or_hallucination: content not in the source
- other_meaning: any other meaning change
- style_only: the two differ only in wording/fluency with the same meaning
Rules:
- If the two have the same meaning (style-only differences), answer "tie" and set meaning_differs=false.
- A translation that includes content from the previous turns that is not in the current turn counts as addition_or_hallucination.
- Do not prefer the longer or more fluent one by default. Do not guess which system produced which.
- difference_type lists the kinds of meaning difference between A and B (style_only if none).
- note: one short sentence naming the decisive difference.

Return one judgment per item, using each item's "id" exactly.`

const files = []
for (let b = 0; b < 12; b++) for (let j = 0; j < 3; j++) {
  const bb = String(b).padStart(2, '0')
  files.push({ b, j, file: `${DIR}/batch${bb}_judge${j}.json` })
}

phase('Judge')
const results = await parallel(files.map(f => () =>
  agent(prompt(f.file), { label: `batch${f.b}-judge${f.j}`, phase: 'Judge', schema: SCHEMA })
    .then(r => r ? { b: f.b, j: f.j, judgments: r.judgments } : null)))

const ok = results.filter(Boolean)
const missing = files.length - ok.length
if (missing) log(`${missing} judge runs returned nothing (skipped/failed) — reported in output`)
return { runs: ok, missing_runs: missing }
