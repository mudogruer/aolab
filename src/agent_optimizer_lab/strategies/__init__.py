"""Optimization strategies sit outside the benchmark core.

Import a concrete module, such as ``strategies.hybrid`` or
``strategies.inventory_extraction``, when a caller needs it. Importing this
package does not register a strategy or call a provider.
"""
