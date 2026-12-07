"""Input transformations sit outside the benchmark core.

Import a concrete module, such as ``transforms.adapter`` or
``transforms.scope_context``, when a caller needs it. Importing this package
does not register a transformation or call a provider.

An input transformation rewrites or keeps the task input and then delegates
execution. It does not resolve the task itself. A deterministic strategy that
returns a final answer is a different contract.
"""
