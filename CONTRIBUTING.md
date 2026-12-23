# Contributing to Fractometry

Bug reports, questions and improvements are welcome. Fractometry is research software maintained by one person, so
please be patient and concrete.

## Reporting a problem

Open an issue (the form asks for what is needed). The most useful report contains:

* the Fractometry version (`Help > About`), the operating system and the Python version;
* the camera (make/model) and the **focal-length source** shown under *Focal length*;
* the text of the report (`Report .TXT`) or the PDF, including its warnings, and the session file (`Save session`);
* if you can share them, the two photographs, or a synthetic pair that shows the same problem.

**Do not upload confidential data** (photographs or measurements that you may not publish). Describe them instead.

For a result that looks wrong, say what you expected and how you know (a reference measurement, a standard profile,
another program). Validation reports from real specimens with reference measurements are especially valuable.

## Contributing code or documentation

1. Fork the repository and create a branch.
2. `pip install -e ".[gui,dev]"`, make the change, add a test (`tests/`) when behaviour changes.
3. `black -l 100 src tests`, `pyflakes src tests` and `pytest` must pass (`pytest -m "not slow"` is the quick set).
4. Open a pull request that says what changed and why. Cite the source for any formula or coefficient.

By submitting a contribution you agree that it is licensed under the Apache License 2.0 (section 5 of the licence);
no separate agreement is needed.

**AI assistance.** Contributions made with generative AI are accepted, but say so in the pull request and make sure you
understand and have tested what you submit. The project itself was built with AI assistance (see the README).
