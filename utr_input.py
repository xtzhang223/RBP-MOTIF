"""Extract task-specific UTRs from annotated full mRNAs, without guessing coordinates."""
from rbp_fusion import clean


def add_input_arguments(parser):
    parser.add_argument('--sequence-column', default='sequence', help='UTR column, or full mRNA column in full-mrna mode')
    parser.add_argument('--input-kind', choices=['utr', 'full-mrna'], default='utr')
    parser.add_argument('--utr-column', help='Annotated UTR sequence column; default utr5 or utr3 for the task')
    parser.add_argument('--utr-start-column', help='UTR start coordinate column; default utr5_start or utr3_start')
    parser.add_argument('--utr-end-column', help='UTR end coordinate column; default utr5_end or utr3_end')
    parser.add_argument('--coordinate-system', choices=['zero-based-half-open', 'one-based-inclusive'],
                        help='Required when extracting by coordinates; never inferred')


def coordinate(value, column):
    value = str(value).strip()
    if not value or not value.isascii() or not value.isdecimal():
        raise ValueError(f'{column} must contain a nonnegative integer coordinate')
    return int(value)


def prepare_inputs(rows, header, args, region):
    """Return normalized UTR strings and extraction metadata; original rows are untouched."""
    if region not in ('5UTR', '3UTR'):
        raise ValueError('Unknown UTR region')
    if not rows:
        raise ValueError('Empty candidate CSV')
    if args.sequence_column not in header:
        raise ValueError(f'Missing sequence column: {args.sequence_column}')
    kind = getattr(args, 'input_kind', 'utr')
    if kind not in ('utr', 'full-mrna'):
        raise ValueError('Unknown input kind')
    utr_column = getattr(args, 'utr_column', None)
    start_column = getattr(args, 'utr_start_column', None)
    end_column = getattr(args, 'utr_end_column', None)
    system = getattr(args, 'coordinate_system', None)
    if bool(start_column) != bool(end_column):
        raise ValueError('Specify both --utr-start-column and --utr-end-column')
    if kind == 'utr' and any((utr_column, start_column, end_column, system)):
        raise ValueError('UTR annotation options require --input-kind full-mrna')
    stem = 'utr5' if region == '5UTR' else 'utr3'
    coordinates_requested = bool(start_column or system)
    if kind == 'full-mrna':
        if utr_column and utr_column not in header:
            raise ValueError(f'Missing annotated UTR column: {utr_column}')
        if not utr_column and stem in header:
            utr_column = stem
        if coordinates_requested or not utr_column:
            start_column = start_column or stem + '_start'
            end_column = end_column or stem + '_end'
            if not system:
                raise ValueError('Coordinate annotations require explicit --coordinate-system; alternatively provide utr5/utr3 sequence columns')
            if system not in ('zero-based-half-open', 'one-based-inclusive'):
                raise ValueError('Unsupported coordinate system')
            if start_column not in header or end_column not in header:
                raise ValueError(f'Missing UTR coordinate columns: {start_column}, {end_column}')
            coordinates_requested = True
    sequences, metadata = [], []
    for number, row in enumerate(rows, 2):
        try:
            raw = row[args.sequence_column]
            if raw is None:
                raise ValueError('Missing sequence value')
            full = clean(raw)
            start = end = ''
            if kind == 'utr':
                sequence = full
                source = 'UTR sequence column'
            else:
                fragment = None
                if utr_column:
                    if not row.get(utr_column):
                        raise ValueError(f'Empty annotated UTR: {utr_column}')
                    fragment = clean(row[utr_column])
                    if fragment not in full:
                        raise ValueError('Annotated UTR sequence does not occur in full mRNA')
                if coordinates_requested:
                    start = coordinate(row.get(start_column, ''), start_column)
                    end = coordinate(row.get(end_column, ''), end_column)
                    if system == 'one-based-inclusive':
                        if start < 1:
                            raise ValueError('One-based start must be >= 1')
                        start -= 1
                    if not 0 <= start < end <= len(full):
                        raise ValueError(f'UTR coordinates outside full mRNA length {len(full)}')
                    sequence = clean(full[start:end])
                    if fragment is not None and fragment != sequence:
                        raise ValueError('UTR sequence annotation disagrees with coordinate annotation')
                    source = 'sequence+coordinates' if fragment is not None else 'coordinates'
                else:
                    sequence = fragment
                    source = 'annotated UTR sequence column'
            sequences.append(sequence)
            metadata.append({'model_input_utr': sequence, 'model_input_region': region,
                             'model_input_length_nt': len(sequence), 'utr_annotation_source': source,
                             'model_input_start_0based': start,
                             'model_input_end_0based_exclusive': end})
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f'CSV row {number}: {error}') from error
    return sequences, metadata
