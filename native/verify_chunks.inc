std::vector<llama_token> part;
part.reserve(control.chunk());
auto decode = [&](int begin, int end) {
    if (begin) kv.visit(ctx, control);
    part.assign(block.begin() + begin, block.begin() + end);
    common_self_decode(ctx, part, pos + begin, true);
};
auto predict = [&](int local, int global) {
    return best(logits(local, false, global), nv);
};
n = control.verify_chunks(block, decode, predict, pending);
