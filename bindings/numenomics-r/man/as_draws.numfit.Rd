\name{as_draws.numfit}
\alias{as_draws.numfit}
\alias{as_draws_array.numfit}
\alias{as_draws_df.numfit}
\alias{as_draws_matrix.numfit}
\title{Convert a \code{numfit} Object to \pkg{posterior} Draws Formats}
\usage{
\method{as_draws_array}{numfit}(x, ...)

\method{as_draws_df}{numfit}(x, ...)

\method{as_draws_matrix}{numfit}(x, ...)

\method{as_draws}{numfit}(x, ...)
}
\arguments{
\item{x}{A \code{numfit} object created by \code{\link[=sample_num]{sample_num()}} or
\code{\link[=load_numfit]{load_numfit()}}.}

\item{...}{Additional arguments forwarded to \pkg{posterior} conversion methods.}
}
\value{
A \code{draws_array}, \code{draws_df}, or \code{draws_matrix} object from the
\pkg{posterior} package with exact chain-major iteration ordering and variable names.
}
\description{
S3 methods registered lazily on \pkg{posterior} generics to convert a \code{numfit}
artifact into \code{posterior::draws_array}, \code{posterior::draws_df}, or
\code{posterior::draws_matrix} for seamless use with \code{posterior::summarise_draws()},
\code{bayesplot}, and \code{loo}.
}
