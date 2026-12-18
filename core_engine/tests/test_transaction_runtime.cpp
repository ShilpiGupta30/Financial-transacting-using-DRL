
#include "TransactionRuntime.hpp"

#include <cassert>
#include <iostream>
#include <stdexcept>
#include <vector>

void testInitialState() {
    TransactionRuntime txn(101, {
        {BurstType::CPU, 4},
        {BurstType::DISK_IO, 3},
        {BurstType::CPU, 2}
    });

    assert(txn.getTransactionID() == 101);
    assert(txn.getState() == RuntimeState::NEW);
    assert(txn.getRemainingBurstTime() == 4);
    assert(!txn.isCompleted());
}

void testCPUToDiskTransition() {
    TransactionRuntime txn(102, {
        {BurstType::CPU, 4},
        {BurstType::DISK_IO, 3},
        {BurstType::CPU, 2}
    });

    txn.admit();
    txn.dispatchCPU();
    txn.executeCPU(4);

    assert(txn.getState() == RuntimeState::IO_QUEUED);
    assert(txn.getCurrentBurstType() == BurstType::DISK_IO);
    assert(txn.getRemainingBurstTime() == 3);
}

void testDiskToCPUTransition() {
    TransactionRuntime txn(103, {
        {BurstType::CPU, 2},
        {BurstType::DISK_IO, 3},
        {BurstType::CPU, 1}
    });

    txn.admit();
    txn.dispatchCPU();
    txn.executeCPU(2);

    txn.startDiskIO();
    txn.executeDiskIO(3);

    assert(txn.getState() == RuntimeState::CPU_READY);
    assert(txn.getCurrentBurstType() == BurstType::CPU);
    assert(txn.getRemainingBurstTime() == 1);
}

void testCompletion() {
    TransactionRuntime txn(104, {
        {BurstType::CPU, 2},
        {BurstType::DISK_IO, 1},
        {BurstType::CPU, 2}
    });

    txn.admit();
    txn.dispatchCPU();
    txn.executeCPU(2);

    txn.startDiskIO();
    txn.executeDiskIO(1);

    txn.dispatchCPU();
    txn.executeCPU(2);

    assert(txn.isCompleted());
    assert(txn.getState() == RuntimeState::COMPLETED);
}

void testInvalidBurstSequence() {
    bool exceptionThrown = false;

    try {
        TransactionRuntime txn(105, {
            {BurstType::CPU, 2},
            {BurstType::CPU, 3}
        });
    }
    catch (const std::invalid_argument&) {
        exceptionThrown = true;
    }

    assert(exceptionThrown);
}

void testAbort() {
    TransactionRuntime txn(106, {
        {BurstType::CPU, 4}
    });

    txn.admit();
    txn.abort();

    assert(txn.getState() == RuntimeState::FAILED);
}

void testInvalidExecution() {
    TransactionRuntime txn(107, {
        {BurstType::CPU, 3}
    });

    txn.admit();
    txn.dispatchCPU();

    bool exceptionThrown = false;

    try {
        txn.executeCPU(5);
    }
    catch (const std::invalid_argument&) {
        exceptionThrown = true;
    }

    assert(exceptionThrown);
}

int main() {
    testInitialState();
    testCPUToDiskTransition();
    testDiskToCPUTransition();
    testCompletion();
    testInvalidBurstSequence();
    testAbort();
    testInvalidExecution();

    std::cout << "All TransactionRuntime tests passed!\n";
    return 0;
}
