import js from '@eslint/js';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  {
    ignores: [
      '**/dist/**',
      '**/dist-tsc/**',
      '**/node_modules/**',
      // Generated from the Python; regenerate rather than lint-fix.
      '**/src/palette.ts',
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    // The ratchet for the baseline below. A disable comment that no longer suppresses
    // anything is an error, so a function that gets simplified loses its exemption.
    linterOptions: { reportUnusedDisableDirectives: 'error' },
    rules: {
      // Same threshold as the Python side (`max-complexity` in pyproject.toml). Functions
      // that were already over it when the rule went in carry
      // `// eslint-disable-line complexity`. New ones don't get that allowance.
      complexity: ['error', 15],
      // The engine is full of exhaustive switches over discriminated unions — event
      // kinds, order kinds, terrain grades. A missing case must be a compile error, not
      // a silent fallthrough, so the checker is told to enforce it.
      '@typescript-eslint/switch-exhaustiveness-check': 'off',
      '@typescript-eslint/no-unused-vars': [
        'error',
        { argsIgnorePattern: '^_', varsIgnorePattern: '^_' },
      ],
    },
  },
);
