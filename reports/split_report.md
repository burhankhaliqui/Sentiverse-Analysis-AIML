# Split Report

The final labeled sentiment data was split into 70/15/15 train, validation, and test files.

- Train rows: 78919
- Validation rows: 16911
- Test rows: 16912

```json
{
  "train": {
    "rows": 78919,
    "sentiment": {
      "negative": 31529,
      "neutral": 26218,
      "positive": 21172
    },
    "language": {
      "unknown": 42540,
      "roman_urdu": 26354,
      "english": 5117,
      "roman_urdu_english_code_switched": 4519,
      "urdu_english_code_switched": 361,
      "urdu": 28
    },
    "script": {
      "latin": 78475,
      "mixed": 361,
      "unknown": 55,
      "urdu": 28
    }
  },
  "validation": {
    "rows": 16911,
    "sentiment": {
      "negative": 6756,
      "neutral": 5618,
      "positive": 4537
    },
    "language": {
      "unknown": 9117,
      "roman_urdu": 5701,
      "english": 1061,
      "roman_urdu_english_code_switched": 963,
      "urdu_english_code_switched": 67,
      "urdu": 2
    },
    "script": {
      "latin": 16829,
      "mixed": 67,
      "unknown": 13,
      "urdu": 2
    }
  },
  "test": {
    "rows": 16912,
    "sentiment": {
      "negative": 6757,
      "neutral": 5618,
      "positive": 4537
    },
    "language": {
      "unknown": 9200,
      "roman_urdu": 5610,
      "english": 1068,
      "roman_urdu_english_code_switched": 957,
      "urdu_english_code_switched": 73,
      "urdu": 4
    },
    "script": {
      "latin": 16818,
      "mixed": 73,
      "unknown": 17,
      "urdu": 4
    }
  }
}
```
