// Alpha-beta search: root, negamax, quiescence and draw detection.
use super::*;

/// `hashes` holds every position before this node; index `root` is the root position and
/// nothing before `floor` (the last null move) counts. One earlier occurrence after the
/// root is a draw; positions up to the root need two, as in a real three-fold.
#[inline]
pub(super) fn is_repetition(hash: u64, hmc: u16, hashes: &[u64], root: usize, floor: usize) -> bool {
    let n = hashes.len();
    let max_back = (hmc as usize).min(n - floor.min(n));
    let mut seen = false;
    let mut i = 2usize;
    while i <= max_back {
        let idx = n - i;
        if hashes[idx] == hash {
            if idx > root || seen {
                return true;
            }
            seen = true;
        }
        i += 2;
    }
    false
}

/// The side to move is in check; reuses the parent's answer when it already asked.
#[inline]
fn stm_in_check(board: &Board, ctx: &SearchCtx) -> bool {
    match ctx.child_check {
        Some((h, c)) if h == board.hash => c,
        _ => board.in_check(board.side_to_move),
    }
}

/// True only if `m` is in the `gen_legal_into` list; may also say false for some legal moves
/// (castling, en passant, or any move while in check), which then go through full generation.
pub(super) fn tt_move_is_legal(board: &Board, m: Move, in_check: bool) -> bool {
    if in_check {
        return false;
    }
    let stm = board.side_to_move;
    let (us, them) = (stm.idx(), stm.opp().idx());
    let (from, to, flag) = (m.from(), m.to(), m.flag());
    let Some(pc) = board.piece_at(from) else { return false };
    let to_bb = to.bb();
    if pc.color != stm || to_bb & board.color_bb[us] != 0 || to_bb & board.piece_bb[them][PieceKind::King.idx()] != 0 {
        return false;
    }
    let capture = to_bb & board.color_bb[them] != 0;
    let occ = board.occupancy;
    let plain = flag == if capture { Move::CAPTURE } else { Move::QUIET };
    let pseudo = match pc.kind {
        PieceKind::Pawn => {
            let (step, start_rank, promo_rank) = if stm == Color::White { (8, 1, 7) } else { (-8, 6, 0) };
            let one = from.0 as i32 + step;
            if m.is_promotion() != (to.rank() == promo_rank) {
                false
            } else if capture {
                (flag == Move::CAPTURE || flag >= Move::PROMO_CAP_KNIGHT) && PAWN_ATTACKS[us][from.idx()] & to_bb != 0
            } else if flag == Move::DOUBLE_PUSH {
                from.rank() == start_rank && to.0 as i32 == one + step && occ & (1u64 << one) == 0
            } else {
                (flag == Move::QUIET || (Move::PROMO_KNIGHT..=Move::PROMO_QUEEN).contains(&flag)) && to.0 as i32 == one
            }
        }
        PieceKind::Knight => plain && KNIGHT_ATTACKS[from.idx()] & to_bb != 0,
        PieceKind::Bishop => plain && bishop_attacks(from, occ) & to_bb != 0,
        PieceKind::Rook => plain && rook_attacks(from, occ) & to_bb != 0,
        PieceKind::Queen => plain && (bishop_attacks(from, occ) | rook_attacks(from, occ)) & to_bb != 0,
        PieceKind::King => plain && KING_ATTACKS[from.idx()] & to_bb != 0,
    };
    if !pseudo {
        return false;
    }
    let bb = &board.piece_bb[them];
    let diag = (bb[PieceKind::Bishop.idx()] | bb[PieceKind::Queen.idx()]) & !to_bb;
    let orth = (bb[PieceKind::Rook.idx()] | bb[PieceKind::Queen.idx()]) & !to_bb;
    if pc.kind == PieceKind::King {
        // The target must not be attacked once the king has left its square.
        let occ = occ ^ from.bb();
        let t = to.idx();
        return (PAWN_ATTACKS[us][t] & bb[PieceKind::Pawn.idx()])
            | (KNIGHT_ATTACKS[t] & bb[PieceKind::Knight.idx()])
            | (KING_ATTACKS[t] & bb[PieceKind::King.idx()])
            | (bishop_attacks(to, occ) & diag)
            | (rook_attacks(to, occ) & orth)
            == 0;
    }
    // Not in check, so only a slider behind `from` on a line to the king can become a checker.
    let king = lsb(board.piece_bb[us][PieceKind::King.idx()]);
    let occ = (occ ^ from.bb()) | to_bb;
    (bishop_attacks(king, occ) & diag) | (rook_attacks(king, occ) & orth) == 0
}

/// SEE-scale gain from taking the piece the opponent just moved, which a null move would let it save.
#[inline]
fn last_moved_en_prise(board: &Board, ctx: &SearchCtx, ply: usize) -> i32 {
    let Some((_, to)) = ctx.played[ply] else { return 0 };
    let sq = Square(to);
    let us = board.side_to_move;
    let Some(pc) = board.piece_at(sq) else { return 0 };
    if pc.color == us || pc.kind == PieceKind::King {
        return 0;
    }
    let att = board.attackers_of_square(sq, us);
    if att == 0 {
        return 0;
    }
    let v = SEE_VALUES[pc.kind.idx()];
    if board.attackers_of_square(sq, us.opp()) == 0 {
        return v;
    }
    let cheapest = (0..6).find(|&k| att & board.piece_bb[us.idx()][k] != 0).map_or(v, |k| SEE_VALUES[k]);
    (v - cheapest).max(0)
}

/// Only dead draws (K vs K, K+minor vs K); KN vs KN and similar are left to eval.
#[inline]
pub(super) fn is_insufficient_material(board: &Board) -> bool {
    let w = Color::White.idx();
    let b = Color::Black.idx();
    if board.piece_bb[w][PieceKind::Pawn.idx()]
        | board.piece_bb[b][PieceKind::Pawn.idx()]
        | board.piece_bb[w][PieceKind::Rook.idx()]
        | board.piece_bb[b][PieceKind::Rook.idx()]
        | board.piece_bb[w][PieceKind::Queen.idx()]
        | board.piece_bb[b][PieceKind::Queen.idx()]
        != 0
    {
        return false;
    }
    let minors = board.piece_bb[w][PieceKind::Knight.idx()]
        | board.piece_bb[w][PieceKind::Bishop.idx()]
        | board.piece_bb[b][PieceKind::Knight.idx()]
        | board.piece_bb[b][PieceKind::Bishop.idx()];
    minors.count_ones() <= 1
}

/// On fail high the new move is adopted at once; on fail low the previous best is kept.
/// The flag is true when the iteration ended on such a fail high, so the score is only a lower bound.
pub(super) fn search_root_aspiration(
    board: &mut Board,
    depth: u32,
    prev_best: Option<Move>,
    prev_score: i32,
    ctx: &mut SearchCtx,
    tt: &mut Tt,
) -> (Option<Move>, i32, bool) {
    let p = ctx.params;
    if depth < p.asp_min_depth as u32 || prev_score.abs() >= MATE_THRESHOLD {
        let (m, s) = search_root(board, depth, prev_best, -INF, INF, ctx, tt);
        return (m, s, false);
    }

    let mut delta = p.asp_delta;
    let mut alpha = (prev_score - delta).max(-INF);
    let mut beta = (prev_score + delta).min(INF);
    let mut best = prev_best;
    loop {
        let (m, s) = search_root(board, depth, best, alpha, beta, ctx, tt);
        if ctx.stop {
            // A fail-low interrupted by time is not an upgrade, so keep the prior best.
            if s > alpha {
                if let Some(mm) = m {
                    best = Some(mm);
                }
            }
            return (best, s, false);
        }
        if s <= alpha {
            beta = (alpha + beta) / 2;
            alpha = (s - delta).max(-INF);
        } else if s >= beta {
            // A fail-high is never re-searched: the next iteration measures it.
            if m.is_some() {
                return (m, s, true);
            }
            beta = (s + delta).min(INF);
        } else {
            if let Some(mm) = m {
                best = Some(mm);
            }
            return (best, s, false);
        }
        delta += delta / 2 + 1;
        if delta >= p.asp_full_window {
            alpha = -INF;
            beta = INF;
        }
    }
}

#[inline]
pub(super) fn root_node_idx(m: Move) -> usize {
    m.from().idx() * 64 + m.to().idx()
}

pub(super) fn search_root(
    board: &mut Board,
    depth: u32,
    pv: Option<Move>,
    mut alpha: i32,
    beta: i32,
    ctx: &mut SearchCtx,
    tt: &mut Tt,
) -> (Option<Move>, i32) {
    let mut moves = MoveList::new();
    board.gen_legal_into(&mut moves);
    if moves.is_empty() {
        let s = if board.in_check(board.side_to_move) { -MATE_SCORE } else { 0 };
        return (None, s);
    }
    let root_hash = board.hash;
    let original_alpha = alpha;
    ctx.pv_len[0] = 0;
    let raw_eval = if board.in_check(board.side_to_move) { None } else { Some(ctx.accs.evaluate(board)) };
    ctx.evals[0] = raw_eval.map(|ev| ctx.corrected_eval(board, ev));
    let tt_move = tt.probe(root_hash).map(|e| Move(e.move_packed));
    ctx.threats[0] = threat_map(board);
    ctx.defended[0] = defence_maps(board);
    let mut sm = ScoredMoves::from_list(&moves, board, pv, tt_move, ctx, 0);
    let mut best: Option<Move> = None;
    let mut best_score = -INF;
    let root_in_check = raw_eval.is_none();
    for i in 0..sm.len {
        let (m, _) = sm.pop_best(i);
        let nodes_before = ctx.nodes;
        let move_key = piece_key(board, m);
        let undo = board.make_move(m);
        ctx.played[1] = Some(move_key);
        ctx.follow_pv[1] = ctx.last_pv.first() == Some(&m);
        ctx.accs.push_after(board, m, &undo);
        ctx.hashes.push(root_hash);
        let mut score;
        if i == 0 {
            score = -negamax(board, depth.saturating_sub(1), -beta, -alpha, 1, ctx, tt, true, None, false);
        } else {
            let full = depth.saturating_sub(1);
            let quiet = !m.is_capture() && !m.is_promotion();
            let mut reduced = full;
            if depth >= 3 && i >= 3 && quiet && !root_in_check && !board.in_check(board.side_to_move) {
                let r = ctx.lmr[(depth as usize).min(63)][(i + 1).min(63)] - ctx.params.lmr_root_offset;
                reduced = (full as i32 - r / 1024).clamp(1, full as i32) as u32;
            }
            score = -negamax(board, reduced, -alpha - 1, -alpha, 1, ctx, tt, true, None, true);
            if reduced < full && !ctx.stop && score > alpha {
                score = -negamax(board, full, -alpha - 1, -alpha, 1, ctx, tt, true, None, true);
            }
            if !ctx.stop && score > alpha && score < beta {
                score = -negamax(board, full, -beta, -alpha, 1, ctx, tt, true, None, false);
            }
        }
        ctx.hashes.pop();
        ctx.accs.pop();
        board.unmake_move(m, undo);
        ctx.root_nodes[root_node_idx(m)] += ctx.nodes - nodes_before;
        if ctx.stop {
            return (best, best_score);
        }
        if score > best_score {
            best_score = score;
            best = Some(m);
            ctx.update_pv(0, m);
            if score > alpha {
                alpha = score;
            }
            if score >= beta {
                break;
            }
        }
    }
    let bound = if best_score >= beta {
        BOUND_LOWER
    } else if best_score > original_alpha {
        BOUND_EXACT
    } else {
        BOUND_UPPER
    };
    if best.is_some() {
        // After a fail-low `best` only has the highest upper bound; keep the stored move so the re-search starts with it.
        let mv = if bound == BOUND_UPPER { None } else { best };
        tt.store(root_hash, mv, tt_score_to_store(best_score, 0), raw_eval, depth.min(255) as u8, bound, true);
    }
    (best, best_score)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn negamax(
    board: &mut Board,
    depth: u32,
    mut alpha: i32,
    beta: i32,
    ply: u32,
    ctx: &mut SearchCtx,
    tt: &mut Tt,
    allow_null: bool,
    excluded: Option<Move>,
    // Expected to fail high (a non-PV node whose parent expects to fail low).
    cut_node: bool,
) -> i32 {
    ctx.pv_len[ply as usize] = ply as usize;
    if ply as usize >= MAX_PLY {
        return ctx.accs.evaluate(board);
    }

    let original_alpha = alpha;
    let pv_node = beta - alpha > 1;
    let ply_i = ply as i32;
    let ply_us = ply as usize;
    let hash = board.hash;

    // Before the TT probe so a drawn line never returns a stale score; skipped at the root.
    if ply > 0 {
        if is_repetition(hash, board.halfmove_clock, &ctx.hashes, ctx.root_idx, ctx.rep_floor)
            || is_insufficient_material(board)
        {
            return 0;
        }
        if board.halfmove_clock >= 100 {
            // Checkmate takes precedence over the fifty-move rule.
            if !stm_in_check(board, ctx) {
                return 0;
            }
            let mut ml = MoveList::new();
            board.gen_legal_into(&mut ml);
            return if ml.is_empty() { -MATE_SCORE + ply_i } else { 0 };
        }
    }

    // qsearch counts the node and checks the clock itself.
    if depth == 0 {
        return qsearch(board, alpha, beta, ply, ctx, tt);
    }
    if ctx.check() {
        return 0;
    }
    ctx.seldepth = ctx.seldepth.max(ply as usize);

    let mut tt_move: Option<Move> = None;
    let mut tt_score: Option<i32> = None;
    let mut tt_depth: u32 = 0;
    let mut tt_bound: u8 = BOUND_NONE;
    let mut tt_eval: Option<i32> = None;
    // On the PV now or at some earlier visit.
    let mut tt_pv = pv_node;
    // In a singular search the TT entry covers the full move set, so don't cut or overwrite it.
    if excluded.is_none() {
        if let Some(entry) = tt.probe(hash) {
            tt_pv |= entry.pv();
            if entry.move_packed != 0 {
                tt_move = Some(Move(entry.move_packed));
            }
            let s = tt_score_from_probe(entry.score, ply_i);
            tt_score = Some(s);
            tt_depth = entry.depth as u32;
            tt_bound = entry.bound();
            tt_eval = entry.eval();
            if !pv_node && tt_depth >= depth {
                match tt_bound {
                    BOUND_EXACT => return s,
                    BOUND_LOWER if s >= beta => return s,
                    BOUND_UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }
    }

    let in_check = stm_in_check(board, ctx);
    let p = ctx.params;
    let cached = ctx.child_eval.filter(|c| c.0 == hash).map(|c| c.1);
    let raw_eval = if in_check { None } else { Some(tt_eval.or(cached).unwrap_or_else(|| ctx.cached_raw_eval(board))) };
    let static_eval = raw_eval.map(|ev| ctx.corrected_eval(board, ev));
    let eval = static_eval.map(|ev| adjust_eval(ev, tt_score, tt_bound));
    ctx.evals[ply_us] = static_eval;
    // Compare with our previous turn; fall back a full move if that node was in check.
    let improving = match static_eval {
        None => false,
        Some(ev) => {
            let back = |n: usize| if ply_us >= n { ctx.evals[ply_us - n] } else { None };
            back(2).or_else(|| back(4)).is_none_or(|e| ev > e)
        }
    };

    // Razoring: far below alpha at low depth, trust qsearch if it agrees.
    if !pv_node
        && !in_check
        && excluded.is_none()
        && depth <= p.razor_max_depth as u32
        && alpha.abs() < MATE_THRESHOLD
        && eval.unwrap() + p.razor_margin * depth as i32 <= alpha
    {
        // qsearch would evaluate this same position again.
        ctx.child_eval = Some((hash, raw_eval.unwrap()));
        let score = qsearch(board, alpha, alpha + 1, ply, ctx, tt);
        if ctx.stop {
            return alpha;
        }
        if score <= alpha {
            return score;
        }
    }

    if !pv_node
        && !in_check
        && depth >= 1
        && depth <= p.rfp_max_depth as u32
        && beta.abs() < MATE_THRESHOLD
        && eval.unwrap() - p.rfp_margin * (depth as i32 - improving as i32) >= beta
        // A threatened piece costs the tempo the margin assumes we have: then demand one more depth of margin.
        && (eval.unwrap() - p.rfp_margin * (depth as i32 - improving as i32) - p.rfp_margin * p.rfp_threat_depth / 64 >= beta
            || lesser_threats(board) == 0)
    {
        return (eval.unwrap() + beta) / 2;
    }

    let mut near_null = false;
    if !pv_node && allow_null && !in_check && depth >= p.nmp_min_depth as u32 {
        let stm_idx = board.side_to_move.idx();
        let non_pawn_bb = board.piece_bb[stm_idx][PieceKind::Knight.idx()]
            | board.piece_bb[stm_idx][PieceKind::Bishop.idx()]
            | board.piece_bb[stm_idx][PieceKind::Rook.idx()]
            | board.piece_bb[stm_idx][PieceKind::Queen.idx()];
        if non_pawn_bb != 0
            && eval.unwrap() >= beta
            && eval.unwrap() - beta >= p.nmp_en_prise_mul * last_moved_en_prise(board, ctx, ply_us) / 16
        {
            let r = p.nmp_base_r as u32 + (depth / p.nmp_divisor as u32);
            let undo = board.make_null_move();
            tt.prefetch(board.hash);
            ctx.prefetch_eval(board.hash);
            ctx.accs.push_null();
            if ply_us + 1 < MAX_PLY {
                ctx.played[ply_us + 1] = None;
                ctx.follow_pv[ply_us + 1] = false;
            }
            ctx.hashes.push(hash);
            let floor = std::mem::replace(&mut ctx.rep_floor, ctx.hashes.len());
            let null_score =
                -negamax(board, depth.saturating_sub(1 + r), -beta, -beta + 1, ply + 1, ctx, tt, false, None, false);
            ctx.rep_floor = floor;
            ctx.hashes.pop();
            ctx.accs.pop_null();
            board.unmake_null_move(undo);
            if ctx.stop {
                return alpha;
            }
            if null_score >= beta {
                return beta;
            }
            // A pass that only just failed suggests a real move will hold: search one ply shallower.
            near_null = null_score >= beta - p.nmp_near_margin;
        }
    }
    let depth = depth - near_null as u32;

    // Internal iterative reduction: a PV or cut node with no TT move, or with a much shallower TT entry,
    // was never searched well at this depth, so search it a ply shallower. Nodes on the previous
    // iteration's PV keep their depth. (Stockfish 19's form plus the shallow-entry rule; 2026-11-28
    // +7.9 +- 5.9 and +3.3 +- 4.2 at 10+0.1 vs 3.15.5, the old all-node IIR was removed in 3.15.2.)
    let depth = if excluded.is_none()
        && (pv_node || cut_node)
        && depth >= p.iir_min_depth as u32
        && (tt_move.is_none() || tt_depth + (p.iir_tt_gap as u32) < depth)
        && !ctx.follow_pv[ply_us]
    {
        depth - 1
    } else {
        depth
    };

    // ProbCut: a capture that clears beta by a margin at reduced depth very likely refutes this node.
    let pc_beta = beta + p.probcut_margin;
    if !pv_node
        && !in_check
        && excluded.is_none()
        && depth >= p.probcut_min_depth as u32
        && beta.abs() < MATE_THRESHOLD
        && !(tt_depth + 3 >= depth && tt_score.is_some_and(|s| s < pc_beta))
    {
        let se = static_eval.unwrap();
        let mut noisy = MoveList::new();
        board.gen_noisy_into(&mut noisy);
        let mut pc = ScoredMoves::empty();
        for k in 0..noisy.len() {
            let m = noisy.get(k);
            // Only moves whose material swing alone can bridge the gap to pc_beta.
            if see_ge(board, m, pc_beta - se) {
                pc.push(m, if Some(m) == tt_move { 1_000_000 } else { qscore(m, board) });
            }
        }
        let pc_depth = depth - 4;
        for k in 0..pc.len {
            let (m, _) = pc.pop_best(k);
            let key = piece_key(board, m);
            let undo = board.make_move(m);
            tt.prefetch(board.hash);
            if ply_us + 1 < MAX_PLY {
                ctx.played[ply_us + 1] = Some(key);
                ctx.follow_pv[ply_us + 1] = false;
            }
            ctx.accs.push_after(board, m, &undo);
            ctx.hashes.push(hash);
            // A cheap qsearch filters out moves that don't even hold up tactically.
            let mut score = -qsearch(board, -pc_beta, -pc_beta + 1, ply + 1, ctx, tt);
            if score >= pc_beta && pc_depth > 0 && !ctx.stop {
                score = -negamax(board, pc_depth, -pc_beta, -pc_beta + 1, ply + 1, ctx, tt, true, None, false);
            }
            ctx.hashes.pop();
            ctx.accs.pop();
            board.unmake_move(m, undo);
            if ctx.stop {
                return alpha;
            }
            if score >= pc_beta {
                tt.store(hash, Some(m), tt_score_to_store(score, ply_i), raw_eval, (pc_depth + 1) as u8, BOUND_LOWER, tt_pv);
                return score;
            }
        }
    }

    // A legal TT move is searched before the rest are generated, since it often cuts.
    let early_tt = tt_move.filter(|&m| tt_move_is_legal(board, m, in_check));
    let mut moves = MoveList::new();
    if early_tt.is_none() {
        board.gen_legal_into(&mut moves);
        if moves.is_empty() {
            if in_check {
                return -MATE_SCORE + ply_i;
            }
            return 0;
        }
    }

    let threats = threat_map(board);
    ctx.threats[ply_us] = threats;
    ctx.defended[ply_us] = defence_maps(board);
    let rows = HistRows::new(ctx, board, ply_us);
    let mut sm = ScoredMoves::empty();
    match early_tt {
        Some(m) => sm.push(m, 2_000_000),
        None => sm.fill_tt_move_first(&moves, board, tt_move, ctx, ply_us, &rows),
    }
    let mut best_move: Option<Move> = None;
    let mut best_score = -INF;
    let mut searched_quiets: [Move; 64] = [Move(0); 64];
    let mut sq_n: usize = 0;
    // Best post-move eval gain among the reduced siblings so far.
    let mut best_delta = i32::MAX;

    // Quiets dropped once pruning covers them all; they still count toward the move index.
    let mut skipped = 0usize;
    for slot in 0.. {
        if slot == 1 && early_tt.is_some() {
            board.gen_legal_into(&mut moves);
            sm.len = 0;
            sm.fill_tt_move_first(&moves, board, tt_move, ctx, ply_us, &rows);
        }
        if slot >= sm.len {
            break;
        }
        if slot == 1 && sm.deferred {
            sm.score_deferred(board, ctx, ply_us, &rows);
        }
        let i = slot + skipped;
        let (m, move_score) = sm.pop_best(slot);
        if Some(m) == excluded {
            continue;
        }

        // Never prune while best_score is a mated score, so forced lines survive.
        let is_quiet = !m.is_capture() && !m.is_promotion();
        let move_hist = if i > 0 && is_quiet { rows.get(ctx, board, m) } else { 0 };
        if i > 0 && !in_check && best_score > -MATE_THRESHOLD {
            if is_quiet
                && depth <= p.lmp_max_depth as u32
                && i as i32 >= (p.lmp_base + (depth as i32) * (depth as i32)) / (2 - improving as i32)
            {
                skipped += sm.drop_quiets_after(slot);
                continue;
            }
            // Only this move goes: a killer ahead of the history-sorted quiets may score lower than they do.
            if is_quiet
                && depth <= p.fp_max_depth as u32
                && eval.is_some_and(|ev| ev + p.fp_margin * depth as i32 + move_hist / p.fp_hist_div <= alpha)
            {
                continue;
            }
            if depth <= p.see_max_depth as u32 {
                let margin = if is_quiet { p.see_quiet_margin } else { p.see_capt_margin };
                // Past the TT move a capture's score already holds its SEE.
                let bound = -(margin * depth as i32);
                // A quiet move between squares the opponent doesn't attack can't be recaptured, so its SEE is 0.
                let losing = if m.is_capture() {
                    see_from_score(move_score) < bound
                } else if threats & (m.from().bb() | m.to().bb()) == 0 && !m.is_promotion() {
                    bound > 0
                } else {
                    !see_ge(board, m, bound)
                };
                if losing {
                    continue;
                }
            }
        }
        let move_key = piece_key(board, m);

        // Extend a lone TT move, multi-cut if another move beats beta, otherwise reduce it.
        let mut extension: i32 = 0;
        if excluded.is_none()
            && Some(m) == tt_move
            && depth >= p.singular_min_depth as u32
            && tt_depth + 3 >= depth
            && (tt_bound == BOUND_LOWER || tt_bound == BOUND_EXACT)
        {
            if let Some(ts) = tt_score {
                if ts.abs() < MATE_THRESHOLD {
                    let singular_beta = ts - p.singular_margin * depth as i32;
                    let reduced = (depth - 1) / 2;
                    // The excluded search skips the TT, so it would evaluate this position again.
                    if let Some(raw) = raw_eval {
                        ctx.child_eval = Some((hash, raw));
                    }
                    let value = negamax(
                        board,
                        reduced,
                        singular_beta - 1,
                        singular_beta,
                        ply,
                        ctx,
                        tt,
                        false,
                        Some(m),
                        cut_node,
                    );
                    // The excluded search shares this ply's PV slot.
                    ctx.pv_len[ply_us] = ply_us;
                    if ctx.stop {
                        return best_score;
                    }
                    if value < singular_beta {
                        extension = 1;
                    } else if singular_beta >= beta {
                        return singular_beta;
                    } else if ts >= beta {
                        extension = -2;
                    } else if !pv_node {
                        extension = -1;
                    }
                }
            }
        }
        let new_depth = ((depth as i32 - 1) + extension).max(0) as u32;

        let undo = board.make_move(m);
        tt.prefetch(board.hash);
        ctx.prefetch_eval(board.hash);
        if ply_us + 1 < MAX_PLY {
            ctx.played[ply_us + 1] = Some(move_key);
            ctx.follow_pv[ply_us + 1] = ctx.follow_pv[ply_us] && ctx.last_pv.get(ply_us) == Some(&m);
        }
        ctx.accs.push_after(board, m, &undo);
        ctx.hashes.push(hash);
        if is_quiet && sq_n < searched_quiets.len() {
            searched_quiets[sq_n] = m;
            sq_n += 1;
        }

        let mut score;
        if i == 0 {
            score = -negamax(board, new_depth, -beta, -alpha, ply + 1, ctx, tt, true, None, !pv_node && !cut_node);
        } else {
            // Captures are reduced too, except in PV nodes.
            let noisy = m.is_capture() || m.is_promotion();
            let do_lmr = depth >= p.lmr_min_depth as u32
                && i >= p.lmr_min_move as usize + pv_node as usize
                && !(pv_node && noisy);
            let mut reduced = new_depth;
            if do_lmr {
                let mut r = ctx.lmr[(depth as usize).min(63)][(i + 1).min(63)];
                if noisy {
                    r -= p.lmr_capt_offset;
                } else {
                    r -= (move_hist * 1024 / p.lmr_history_div).clamp(-p.lmr_hist_clamp, p.lmr_hist_clamp);
                    if ctx.killers[ply_us].contains(&Some(m)) {
                        r -= p.lmr_killer;
                    }
                }
                r += p.lmr_not_improving * !improving as i32;
                r += p.lmr_cut_node * cut_node as i32;
                r -= p.lmr_tt_pv * tt_pv as i32;
                let gives_check = board.in_check(board.side_to_move);
                ctx.child_check = Some((board.hash, gives_check));
                r -= p.lmr_check * gives_check as i32;
                r += p.lmr_tt_capture * tt_move.is_some_and(|t| t.is_capture()) as i32;
                // Static eval after the move, from our side: a rise earns depth back, a clear drop costs more.
                if let (Some(se), false) = (static_eval, gives_check) {
                    let raw = tt.probe(board.hash).and_then(|e| e.eval()).unwrap_or_else(|| ctx.cached_raw_eval(board));
                    ctx.child_eval = Some((board.hash, raw));
                    let after = -ctx.corrected_eval(board, raw);
                    let delta = after - se;
                    if delta > 0 && r >= p.lmr_eval_gain_min {
                        r -= p.lmr_eval_gain;
                    } else if delta < -p.lmr_eval_drop_margin {
                        r += p.lmr_eval_drop;
                    }
                    // A late move that looks better than every reduced sibling before it breaks a record.
                    if best_delta == i32::MAX {
                        best_delta = delta;
                    } else if delta > best_delta {
                        best_delta = delta;
                        r -= p.lmr_record;
                    }
                    // A move whose eval already clears alpha can change the result; one far below it hardly can.
                    if alpha.abs() < MATE_THRESHOLD {
                        r -= ((after - alpha) * p.lmr_voi_mul / 8).clamp(-p.lmr_voi_clamp, p.lmr_voi_clamp);
                    }
                }
                reduced = (new_depth as i32 - r / 1024).clamp(1, new_depth.max(1) as i32) as u32;
            }

            score = -negamax(board, reduced, -alpha - 1, -alpha, ply + 1, ctx, tt, true, None, do_lmr || !cut_node);

            // A reduced move that beat alpha is re-searched, deeper if it looks clearly
            // better than the best so far and shallower if barely.
            let mut full = new_depth;
            if reduced < new_depth && !ctx.stop && score > alpha {
                if best_score > -INF {
                    if score > best_score + p.lmr_deeper_margin {
                        full += 1;
                    } else if score < best_score + p.lmr_shallower_margin {
                        full -= 1;
                    }
                }
                if full > reduced {
                    score = -negamax(board, full, -alpha - 1, -alpha, ply + 1, ctx, tt, true, None, !cut_node);
                }
            }

            if !ctx.stop && score > alpha && score < beta {
                score = -negamax(board, full, -beta, -alpha, ply + 1, ctx, tt, true, None, false);
            }
        }

        ctx.hashes.pop();
        ctx.accs.pop();

        board.unmake_move(m, undo);
        if ctx.stop {
            return best_score;
        }
        if score > best_score {
            best_score = score;
            best_move = Some(m);
        }
        if score >= beta {
            if !m.is_capture() && !m.is_promotion() {
                ctx.update_killers(ply_us, m);
                ctx.update_quiet_histories(board, ply_us, m, &searched_quiets[..sq_n], depth);
            }
            if excluded.is_none() {
                tt.store(
                    hash,
                    Some(m),
                    tt_score_to_store(best_score, ply_i),
                    raw_eval,
                    depth.min(255) as u8,
                    BOUND_LOWER,
                    tt_pv,
                );
                if let (Some(raw), Some(se)) = (raw_eval, static_eval) {
                    ctx.update_correction(board, raw, se, best_score, Some(m), BOUND_LOWER, depth);
                }
            }
            return best_score;
        }
        if score > alpha {
            alpha = score;
            ctx.update_pv(ply_us, m);
        }
    }

    let bound = if best_score > original_alpha { BOUND_EXACT } else { BOUND_UPPER };
    if excluded.is_none() {
        tt.store(
            hash,
            if bound == BOUND_UPPER { None } else { best_move },
            tt_score_to_store(best_score, ply_i),
            raw_eval,
            depth.min(255) as u8,
            bound,
            tt_pv,
        );
        if let (Some(raw), Some(se)) = (raw_eval, static_eval) {
            ctx.update_correction(board, raw, se, best_score, best_move, bound, depth);
        }
    }
    best_score
}

pub(super) fn qsearch(board: &mut Board, mut alpha: i32, beta: i32, ply: u32, ctx: &mut SearchCtx, tt: &mut Tt) -> i32 {
    if ctx.check() {
        return 0;
    }
    ctx.seldepth = ctx.seldepth.max(ply as usize);

    let pv_node = beta - alpha > 1;
    let original_alpha = alpha;
    let hash = board.hash;
    let ply_i = ply as i32;

    let mut tt_move: Option<Move> = None;
    let mut tt_score: Option<i32> = None;
    let mut tt_bound = BOUND_NONE;
    let mut tt_eval: Option<i32> = None;
    let mut tt_pv = pv_node;
    if let Some(entry) = tt.probe(hash) {
        tt_pv |= entry.pv();
        if entry.move_packed != 0 {
            tt_move = Some(Move(entry.move_packed));
        }
        let s = tt_score_from_probe(entry.score, ply_i);
        tt_score = Some(s);
        tt_bound = entry.bound();
        tt_eval = entry.eval();
        if !pv_node {
            match tt_bound {
                BOUND_EXACT => return s,
                BOUND_LOWER if s >= beta => return s,
                BOUND_UPPER if s <= alpha => return s,
                _ => {}
            }
        }
    }

    let in_check = stm_in_check(board, ctx);

    let mut best_score = -INF;
    let mut raw_eval: Option<i32> = None;
    if !in_check {
        let cached = ctx.child_eval.filter(|c| c.0 == hash).map(|c| c.1);
        let raw = tt_eval.or(cached).unwrap_or_else(|| ctx.accs.evaluate(board));
        raw_eval = Some(raw);
        let stand_pat = adjust_eval(ctx.corrected_eval(board, raw), tt_score, tt_bound);
        best_score = stand_pat;
        if stand_pat >= beta {
            if tt_bound == BOUND_NONE {
                tt.store(hash, None, tt_score_to_store(stand_pat, ply_i), raw_eval, 0, BOUND_LOWER, tt_pv);
            }
            return stand_pat;
        }
        if stand_pat > alpha {
            alpha = stand_pat;
        }
    }

    if (ply as usize) >= MAX_PLY {
        return ctx.accs.evaluate(board);
    }

    // Out of check only captures and promotions are searched, so only those are generated.
    let mut moves = MoveList::new();
    if in_check {
        board.gen_legal_into(&mut moves);
        if moves.is_empty() {
            return -MATE_SCORE + ply as i32;
        }
    } else {
        board.gen_noisy_into(&mut moves);
        if moves.is_empty() && !board.has_legal_move() {
            return 0;
        }
    }

    let mut q = ScoredMoves::empty();
    for i in 0..moves.len() {
        let m = moves.get(i);
        if !in_check && m.is_capture() && !see_ge(board, m, 0) {
            continue;
        }
        let s = if Some(m) == tt_move { 1_000_000 } else { qscore(m, board) };
        q.push(m, s);
    }

    let mut best_move: Option<Move> = None;
    for i in 0..q.len {
        let (m, _) = q.pop_best(i);

        let undo = board.make_move(m);
        tt.prefetch(board.hash);
        ctx.accs.push_after(board, m, &undo);
        let score = -qsearch(board, -beta, -alpha, ply + 1, ctx, tt);
        ctx.accs.pop();
        board.unmake_move(m, undo);
        if ctx.stop {
            return best_score;
        }
        if score > best_score {
            best_score = score;
            best_move = Some(m);
        }
        if score >= beta {
            tt.store(hash, Some(m), tt_score_to_store(best_score, ply_i), raw_eval, 0, BOUND_LOWER, tt_pv);
            return best_score;
        }
        if score > alpha {
            alpha = score;
        }
    }

    let bound = if best_score > original_alpha { BOUND_EXACT } else { BOUND_UPPER };
    tt.store(hash, if bound == BOUND_UPPER { None } else { best_move }, tt_score_to_store(best_score, ply_i), raw_eval, 0, bound, tt_pv);
    best_score
}
