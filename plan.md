1. **Analyze the `main` function in `listen2.py`**: Understand what it does and identify the logical parts (audio setup, TFLite setup, main loop execution, and audio callback).
2. **Refactor using a class**: Create an `AudioClassifier` class (or similar name) to encapsulate the state variables (`audio_buffer`, `interpreter`, `mel_filterbank`, etc.) and prevent them from leaking or requiring too many arguments if extracted into separate functions.
3. **Verify the refactor**:
   - Run existing unit tests (`python3 -m pytest tests/test_listen2.py` and `python3 -m unittest test_listen2.py`).
   - Use `run_in_bash_session` to read the file and ensure there are no syntax errors by running `python3 -m py_compile listen2.py`.
4. **Complete pre-commit steps to ensure proper testing, verification, review, and reflection are done.**
5. **Submit the PR**: Document the refactoring as requested (What, Why, Verification, Result).
