"""The error of library code that the command line reports as its exit."""


class Refusal(Exception):
    """A request the code will not carry out, for a reason its user can act on (a book that is
    not there, a provider that cannot be built, stored data that does not fit): the command line
    exits with its message (`cli.main`); the server shows or logs it. Library code never raises
    `SystemExit`, which would end a server's thread without a trace."""
