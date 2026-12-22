from benchmarks.evaluate_v2 import summarize_rows, _paired_disagreement

# Test backward compatibility
rows = [
    {"model": "m1", "category": "c1", "status": "success", "correct": "True"},
    {"model": "m1", "category": "c1", "status": "success", "correct": "False"},
    {"model": "m1", "category": "c1", "status": "success", "correct": " true "},
    {"model": "m1", "category": "c1", "status": "success", "correct": " false "},
    {"model": "m1", "category": "c1", "status": "success", "correct": ""},  # infrastructure error
]
summary = summarize_rows(rows)
print(f"summarize_rows result: {summary}")
assert len(summary) == 2
for row in summary:
    if row["model"] == "m1":
        assert row["correct"] == 2, f"Expected correct=2, got {row['correct']}"
        assert row["evaluated_responses"] == 4, f"Expected evaluated_responses=4, got {row['evaluated_responses']}"
        assert row["infrastructure_errors"] == 1, f"Expected infrastructure_errors=1, got {row['infrastructure_errors']}"
print("Backward compatibility test passed!")

# Test _paired_disagreement
print("\nRunning _paired_disagreement tests...")

rows1 = [
    {'question_id': 'q1', 'model': 'm1', 'status': 'success', 'correct': 'true', 'category': 'all'},
    {'question_id': 'q1', 'model': 'm1', 'status': 'failed', 'correct': '', 'category': 'all'},
    {'question_id': 'q1', 'model': 'm2', 'status': 'success', 'correct': 'true', 'category': 'all'},
]
rate = _paired_disagreement(rows1, 'all')
print(f'Test 1: rate={rate} (expected: "")')
assert rate == "", f'Expected "", got {rate}'

rows2 = [
    {'question_id': 'q1', 'model': 'm1', 'status': 'success', 'correct': 'true', 'category': 'all'},
    {'question_id': 'q1', 'model': 'm1', 'status': 'success', 'correct': '', 'category': 'all'},
    {'question_id': 'q1', 'model': 'm2', 'status': 'success', 'correct': 'false', 'category': 'all'},
]
rate = _paired_disagreement(rows2, 'all')
print(f'Test 2: rate={rate} (expected: "")')
assert rate == "", f'Expected "", got {rate}'

rows3 = [
    {'question_id': 'q1', 'model': 'm1', 'status': 'success', 'correct': 'true'},
    {'question_id': 'q1', 'model': 'm2', 'status': 'success', 'correct': 'true'},
    {'question_id': 'q2', 'model': 'm1', 'status': 'success', 'correct': 'true'},
    {'question_id': 'q2', 'model': 'm2', 'status': 'success', 'correct': 'false'},
]
rate = _paired_disagreement(rows3, 'all')
print(f'Test 3: rate={rate} (expected: 0.5)')
assert rate == 0.5, f'Expected 0.5, got {rate}'

print("\nAll tests passed!")