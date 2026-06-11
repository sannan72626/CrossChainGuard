// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * AuditRegistry — append-only tamper-proof audit result store on Purechain.
 *
 * Key: keccak256(contract bytecode) — chain-agnostic, content-addressable.
 * Value: verdict + confidence + IPFS pointer to full report.
 *
 * On-chain: hash + verdict + score + model version + IPFS CID + timestamp.
 * Off-chain: full source, graphs, embeddings, fuzzer traces (in IPFS / Postgres).
 *
 * Purechain is zero-gas, so every detection result can be stored free.
 * CO2 per write: ~0 gCO2 (reported in paper ESG section).
 *
 * Stated limitations (see paper):
 *   - Single RPC node — availability/centralisation risk.
 *   - No query engine — exact-key lookup only; queries hit off-chain DB.
 *   - Purechain audit() bundles Slither/Mythril — AuditRegistry is STORAGE only.
 *   - Mainnet and testnet share chainId — validate before production writes.
 */
contract AuditRegistry {

    struct Result {
        string  task;       // "vuln" | "bridge" | "honeypot"
        string  verdict;    // label string (e.g. "reentrancy", "honeypot", "clean")
        uint16  score;      // confidence * 1000  (e.g. 950 = 95.0%)
        string  modelVer;   // e.g. "v3.0-qwen-1.5b"
        string  reportCID;  // IPFS CID of full audit report JSON
        uint256 ts;         // block.timestamp
    }

    // codeHash → Result
    mapping(bytes32 => Result) public results;

    // Ordered list of all audited code hashes (for off-chain indexing)
    bytes32[] public auditedHashes;

    event Audited(
        bytes32 indexed codeHash,
        string  task,
        string  verdict,
        uint16  score,
        string  modelVer,
        string  reportCID,
        uint256 ts
    );

    /**
     * Store or overwrite the audit result for a contract.
     * codeHash = keccak256(contract bytecode or source).
     */
    function store(
        bytes32 codeHash,
        string calldata task,
        string calldata verdict,
        uint16  score,
        string calldata modelVer,
        string calldata reportCID
    ) external {
        bool isNew = bytes(results[codeHash].verdict).length == 0;

        results[codeHash] = Result({
            task:      task,
            verdict:   verdict,
            score:     score,
            modelVer:  modelVer,
            reportCID: reportCID,
            ts:        block.timestamp
        });

        if (isNew) {
            auditedHashes.push(codeHash);
        }

        emit Audited(codeHash, task, verdict, score, modelVer, reportCID, block.timestamp);
    }

    /** Retrieve a stored result by code hash. */
    function getResult(bytes32 codeHash) external view returns (Result memory) {
        return results[codeHash];
    }

    /** Number of unique contracts audited. */
    function totalAudited() external view returns (uint256) {
        return auditedHashes.length;
    }

    /** Paginated listing for off-chain indexers. */
    function listHashes(uint256 offset, uint256 limit)
        external
        view
        returns (bytes32[] memory)
    {
        uint256 n = auditedHashes.length;
        if (offset >= n) return new bytes32[](0);
        uint256 end = offset + limit > n ? n : offset + limit;
        bytes32[] memory page = new bytes32[](end - offset);
        for (uint256 i = offset; i < end; i++) {
            page[i - offset] = auditedHashes[i];
        }
        return page;
    }
}
