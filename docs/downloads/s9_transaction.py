"""Session 9 Q&A demo: a context manager that rolls a DataFrame back if anything
inside the `with` block fails.

Save this next to the phoenixcel/ folder from phoenixcel.zip, start python3 there, and try:

    from phoenixcel.src.dataframe import DataFrame
    from phoenixcel.src.series import Series
    from s9_transaction import transaction

    people = DataFrame.from_dictionary({"name": ["Ada", "Bo"], "age": [36, 12]})
    with transaction(people):
        people["age"] = Series([37, 13])
        people["pet"] = Series(["cat"])   # wrong length: raises ValueError

    people["age"]   # [36, 12]: the first change was rolled back too

It reaches into the row-based DataFrame's _list, so it needs changes if you switch
phoenixcel to storing columns.
"""

from contextlib import contextmanager

class transaction:
    def __init__(self, df):
        self.df = df

    def __enter__(self):
        self.saved = [dict(row) for row in self.df._list]
        return self.df

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            self.df._list = self.saved
        return False


# The same context manager, written as a generator.


@contextmanager


def transaction_from_generator(df):


    saved = [dict(row) for row in df._list]


    try:


        yield df


    except Exception:


        df._list = saved


        raise
