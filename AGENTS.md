# Engineering rules

- Keep one current implementation. Replace superseded mechanisms instead of adding parallel paths, compatibility flags, or fallback modes.
- In the same change, remove obsolete callers, helpers, configuration keys, tests, and documentation. Restore historical behavior from commits, not dormant code.
- Before a redesign, name the mechanisms it deletes or consolidates. Prefer rewriting the existing implementation to adding another layer around it.
- Introduce an abstraction only for actual reuse, not hypothetical future flexibility.
- Preserve correctness and essential validation. Debloating is a maintainability rule, not a net-line-count target.
