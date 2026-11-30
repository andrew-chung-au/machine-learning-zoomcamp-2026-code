**Question**

How do I suppress specific warnings in a Jupyter notebook without ignoring all warnings or error messages?

**Answer**

**Suppress only the warning you want to hide, rather than ignoring all warnings.**

Python's `warnings` module lets you control which warnings are displayed. The course FAQ suggests:

```python
import warnings

warnings.filterwarnings("ignore")
```

This suppresses warnings broadly, including warnings that might be useful when debugging. It does not fix the underlying cause of the warnings. Errors are handled separately and are not generally suppressed by this warning filter.

To suppress a specific warning, use `message`, `category` and `module` to narrow the filter:

```python
import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*sklearn\.utils\.parallel\.delayed.*",
    category=UserWarning,
    module=r"sklearn\.utils\.parallel",
)
```

- `"ignore"` tells Python to suppress warnings that match the filter.
- `message` matches a regular expression against the warning message. Here, it looks for the text `sklearn.utils.parallel.delayed`.
- `category=UserWarning` limits the filter to warnings of this category (including its subclasses).
- `module` limits the filter to warnings attributed to `sklearn.utils.parallel`.

All these conditions must match for the filter to apply. The `r` before a string makes it a raw string, which is useful for writing regular expressions containing backslashes. In the pattern, `\.` matches a literal full stop, while `.*` allows other text before or after the target phrase.

**Why use a specific filter?**

A specific filter helps keep the notebook output readable while leaving unrelated warnings visible. This is preferable when you want to investigate a known warning without hiding other potentially useful messages.

**Example: scikit-learn parallel-processing warning**

When using `GridSearchCV` with `n_jobs=-1`, scikit-learn may display a `UserWarning` about using `sklearn.utils.parallel.delayed` with `sklearn.utils.parallel.Parallel`. This concerns configuration propagation to parallel workers; it does not, by itself, mean that the model or dataset is incorrect.

Setting `n_jobs=1` disables parallel processing and may avoid the warning, but it can make the grid search significantly slower. A targeted warning filter is preferable if you want to retain parallel processing and have confirmed that the warning is understood.

**Important:** A warning filter only changes how matching warnings are handled; it does not fix the underlying issue. If the specific filter does not work, investigate why rather than immediately suppressing all warnings. Warning filters can be affected by when they are installed and by warning-handling behaviour in libraries or parallel workers.