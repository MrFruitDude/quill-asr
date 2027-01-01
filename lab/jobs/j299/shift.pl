#!/usr/bin/perl
# shift.pl NAME WANT.jsonl GOT.jsonl : per line lists of [text, start, end]; how far the times of equal words in GOT are from those in WANT. Numbers only, never a text.
# A fourth value in WANT says what kind of place it is (first, other, cut, ...).
use strict; use warnings; use JSON::PP;
my ($name, $want, $got) = @ARGV;
sub lines { open my $h, '<', $_[0] or die "$_[0]: $!"; map { decode_json $_ } <$h> }
sub bare { my $t = lc $_[0]; $t =~ s/[^a-z0-9']//g; $t }
my @w = lines($want); my @g = lines($got); die "different numbers of lines\n" if @w != @g;
my (%d, $all, $met); $all = $met = 0;
for my $l (0 .. $#w) {
    my ($w, $g) = ($w[$l], $g[$l]); my @a = map { bare($_->[0]) } @$g; my @b = map { bare($_->[0]) } @$w; $all += @b;
    my @pairs;
    if ("@a" eq "@b") { @pairs = map { [$_, $_] } 0 .. $#a }
    else { # runs of three equal words that occur once on both sides, and what follows them
        my (%ca, %cb); push @{$ca{"@a[$_ .. $_ + 2]"}}, $_ for 0 .. $#a - 2; push @{$cb{"@b[$_ .. $_ + 2]"}}, $_ for 0 .. $#b - 2;
        my (%p, %u); for my $k (keys %ca) { next unless @{$ca{$k}} == 1 && $cb{$k} && @{$cb{$k}} == 1; for (0 .. 2) { my ($x, $y) = ($ca{$k}[0] + $_, $cb{$k}[0] + $_); $p{$x} = $y unless exists $p{$x} || $u{$y}++ } }
        my $last = -1; for (sort { $a <=> $b } keys %p) { next if $p{$_} <= $last; $last = $p{$_}; push @pairs, [$_, $last] }
    }
    $met += @pairs;
    for (@pairs) { my ($x, $y) = @$_; my $k = $w->[$y][3] // ($y ? 'other words' : 'first words');
        push @{$d{"$k, start"}}, $g->[$x][1] - $w->[$y][1]; push @{$d{"$k, end"}}, $g->[$x][2] - $w->[$y][2]; }
}
print "$name: $met of $all words met\n";
for my $k (sort keys %d) { my @v = sort { $a <=> $b } @{$d{$k}}; my $n = @v; my @a = sort { $a <=> $b } map { abs } @v; my $in = sub { my $m = shift; 100 * (grep { $_ <= $m + 1e-6 } @a) / $n };
    printf "  %-32s %5d: middle %+.2f (10%% %+.2f, 90%% %+.2f), least %+.2f, most %+.2f; within 0.1 s %.1f%%, 0.2 s %.1f%%, more than 0.5 s off %.1f%%\n", $k, $n, $v[$n / 2], $v[0.1 * $n], $v[0.9 * $n], $v[0], $v[-1], $in->(0.1), $in->(0.2), 100 - $in->(0.5) }
